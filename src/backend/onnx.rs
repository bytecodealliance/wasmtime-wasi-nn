//! Implements a `wasi-nn` [`BackendInner`] using ONNX via the `ort` crate.

use super::{
    BackendError, BackendExecutionContext, BackendFromDir, BackendGraph, BackendInner, NamedTensor,
};
use crate::backend::{Id, read};
use crate::wit::types::{ExecutionTarget, GraphEncoding, Tensor, TensorType};
use crate::{ExecutionContext, Graph};
use half::{bf16, f16};
use ort::{
    ep::{CPU, ExecutionProviderDispatch},
    inputs,
    session::{Session, SessionInputValue, builder::GraphOptimizationLevel},
    value::{
        DynValue, Outlet, PrimitiveTensorElementType, Shape as OrtShape, Tensor as OrtTensor,
        TensorElementType, ValueType,
    },
};

#[cfg(feature = "onnx-cuda")]
use ort::ep::CUDA;

use std::fmt::Debug;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct OnnxBackend();
unsafe impl Send for OnnxBackend {}
unsafe impl Sync for OnnxBackend {}

impl BackendInner for OnnxBackend {
    fn encoding(&self) -> GraphEncoding {
        GraphEncoding::Onnx
    }

    fn load(&mut self, builders: &[&[u8]], target: ExecutionTarget) -> Result<Graph, BackendError> {
        if builders.len() != 1 {
            return Err(BackendError::InvalidNumberOfBuilders(1, builders.len()));
        }

        // Configure execution providers based on target
        let execution_providers = configure_execution_providers(target)?;

        let session = Session::builder()?
            .with_execution_providers(execution_providers)?
            .with_optimization_level(GraphOptimizationLevel::All)?
            .commit_from_memory(builders[0])?;

        let box_: Box<dyn BackendGraph> =
            Box::new(OnnxGraph(Arc::new(Mutex::new(session)), target));
        Ok(box_.into())
    }

    fn as_dir_loadable<'a>(&'a mut self) -> Option<&'a mut dyn BackendFromDir> {
        Some(self)
    }
}

/// Configure execution providers based on the target
fn configure_execution_providers(
    target: ExecutionTarget,
) -> Result<Vec<ExecutionProviderDispatch>, BackendError> {
    match target {
        ExecutionTarget::Cpu => {
            // Use CPU execution provider with default configuration
            tracing::debug!("Using CPU execution provider");
            Ok(vec![CPU::default().build()])
        }
        ExecutionTarget::Gpu => {
            #[cfg(feature = "onnx-cuda")]
            {
                // Use CUDA execution provider for GPU acceleration
                tracing::debug!("Using Nvidia GPU CUDA execution provider");
                Ok(vec![CUDA::default().build()])
            }
            #[cfg(not(feature = "onnx-cuda"))]
            {
                tracing::warn!("GPU CUDA execution provider is not enabled, falling back to CPU");
                Ok(vec![CPU::default().build()])
            }
        }
        ExecutionTarget::Tpu => {
            tracing::warn!(
                "TPU execution target is not supported for ONNX backend yet, falling back to CPU"
            );
            Ok(vec![CPU::default().build()])
        }
    }
}

impl BackendFromDir for OnnxBackend {
    fn load_from_dir(
        &mut self,
        path: &Path,
        target: ExecutionTarget,
    ) -> Result<Graph, BackendError> {
        let model = read(&path.join("model.onnx"))?;
        self.load(&[&model], target)
    }
}

struct OnnxGraph(Arc<Mutex<Session>>, #[allow(dead_code)] ExecutionTarget);
unsafe impl Send for OnnxGraph {}
unsafe impl Sync for OnnxGraph {}

impl BackendGraph for OnnxGraph {
    fn init_execution_context(&self) -> Result<ExecutionContext, BackendError> {
        let session = self.0.lock().unwrap();
        // We need to hold on to the names of the inputs in order for
        // `set_input` to work with both indexes and names. Having the
        // dimensions and type around is useful for validation but could be
        // retrieved from the session.
        let mut inputs = vec![];
        for input in session.inputs() {
            let shape = Shape::from_outlet(input)?;
            inputs.push(TensorSlot {
                shape,
                tensor: None,
            });
        }
        // We need to keep track of the output shapes since they are used for
        // creating the output tensor.
        let mut outputs = vec![];
        for output in session.outputs() {
            let shape = Shape::from_outlet(output)?;
            outputs.push(TensorSlot {
                shape,
                tensor: None,
            });
        }
        let box_: Box<dyn BackendExecutionContext> = Box::new(OnnxExecutionContext {
            session: self.0.clone(),
            inputs,
            outputs,
        });
        Ok(box_.into())
    }
}

struct OnnxExecutionContext {
    session: Arc<Mutex<Session>>,
    inputs: Vec<TensorSlot>,
    outputs: Vec<TensorSlot>,
}

unsafe impl Send for OnnxExecutionContext {}
unsafe impl Sync for OnnxExecutionContext {}

impl OnnxExecutionContext {
    /// Helper function for finding the internal index of a tensor by [`Id`].
    fn find(&self, id: Id, list: &[TensorSlot]) -> Result<usize, BackendError> {
        let index = match id {
            Id::Index(i) => {
                let i = i as usize;
                if i < list.len() {
                    i
                } else {
                    return Err(BackendError::BackendAccess(wasmtime::format_err!(
                        "incorrect tensor index: {i} >= {}",
                        list.len()
                    )));
                }
            }
            Id::Name(n) => list.iter().position(|s| s.shape.name == n).ok_or_else(|| {
                BackendError::BackendAccess(wasmtime::format_err!("unknown tensor name: {n}"))
            })?,
        };
        Ok(index)
    }
}

impl BackendExecutionContext for OnnxExecutionContext {
    fn set_input(&mut self, id: Id, tensor: &Tensor) -> Result<(), BackendError> {
        let index = self.find(id, &self.inputs)?;
        let input = &mut self.inputs[index];
        if let Err(e) = input.shape.matches(tensor) {
            return Err(e.into());
        }
        // Hold the tensor data on the context until `compute` is called.
        input.tensor.replace(tensor.clone());
        Ok(())
    }

    fn compute(
        &mut self,
        inputs: Option<Vec<NamedTensor>>,
    ) -> Result<Option<Vec<NamedTensor>>, BackendError> {
        match inputs {
            // WIT
            Some(inputs) => {
                for slot in &mut self.inputs {
                    slot.tensor = None;
                }
                for input in &inputs {
                    let index = self
                        .inputs
                        .iter()
                        .position(|slot| slot.shape.name == input.name);
                    let index = match index {
                        Some(idx) => idx,
                        None => {
                            // Try to convert name to index
                            if let Ok(idx) = input.name.parse::<usize>() {
                                if idx < self.inputs.len() {
                                    idx
                                } else {
                                    return Err(BackendError::BackendAccess(
                                        wasmtime::format_err!("Input index out of range: {idx}"),
                                    ));
                                }
                            } else {
                                return Err(BackendError::BackendAccess(wasmtime::format_err!(
                                    "Unknown input tensor name: {}",
                                    input.name
                                )));
                            }
                        }
                    };

                    let input_slot = &mut self.inputs[index];
                    if let Err(e) = input_slot.shape.matches(&input.tensor) {
                        return Err(e.into());
                    }
                    input_slot.tensor.replace(input.tensor.clone());
                }

                let mut session_inputs: Vec<SessionInputValue<'_>> = vec![];
                for i in &self.inputs {
                    session_inputs.extend(to_input_value(i)?);
                }
                let mut session = self.session.lock().unwrap();
                let session_outputs = session.run(session_inputs.as_slice())?;

                let mut output_tensors = Vec::new();
                for i in 0..self.outputs.len() {
                    let output = &mut self.outputs[i];
                    let tensor = to_output_tensor(&session_outputs[i], output.shape.ty)?;
                    output.tensor.replace(tensor.clone());
                    output_tensors.push(NamedTensor {
                        name: output.shape.name.clone(),
                        tensor,
                    });
                }
                Ok(Some(output_tensors))
            }

            // WITX
            None => {
                let mut session_inputs: Vec<SessionInputValue<'_>> = vec![];
                for i in &self.inputs {
                    session_inputs.extend(to_input_value(i)?);
                }
                let mut session = self.session.lock().unwrap();
                let session_outputs = session.run(session_inputs.as_slice())?;
                for i in 0..self.outputs.len() {
                    let output = &mut self.outputs[i];
                    let tensor = to_output_tensor(&session_outputs[i], output.shape.ty)?;
                    output.tensor.replace(tensor);
                }
                Ok(None)
            }
        }
    }

    fn get_output(&mut self, id: Id) -> Result<Tensor, BackendError> {
        let index = self.find(id, &self.outputs)?;
        let output = &self.outputs[index];
        if let Some(tensor) = &output.tensor {
            Ok(tensor.clone())
        } else {
            Err(BackendError::BackendAccess(wasmtime::format_err!(
                "missing output tensor: {}; has `compute` been called?",
                output.shape.name
            )))
        }
    }
}

impl<R> From<ort::Error<R>> for BackendError {
    fn from(e: ort::Error<R>) -> Self {
        BackendError::BackendAccess(wasmtime::format_err!("{e}"))
    }
}

/// Holds a slot for ONNX session inputs and outputs.
///
/// TODO: it seems unfortunate that we have to "hold" some extra data per
/// session but in the input case, this is necessary for name-based indexing.
struct TensorSlot {
    shape: Shape,
    tensor: Option<Tensor>,
}

/// Describes a tensor in ONNX terms.
struct Shape {
    name: String,
    dimensions: Vec<i64>,
    ty: TensorType,
}

impl Shape {
    fn from_outlet(outlet: &Outlet) -> Result<Self, BackendError> {
        let name = outlet.name().to_string();
        let (dimensions, ty) = convert_value_type(outlet.dtype())?;
        Ok(Self {
            name,
            dimensions,
            ty,
        })
    }

    fn matches(&self, tensor: &Tensor) -> wasmtime::Result<()> {
        if self.dimensions.len() != tensor.dimensions.len() {
            return Err(wasmtime::format_err!(
                "input tensor cardinality does not match model: {:?} != {:?}",
                self.dimensions,
                tensor.dimensions
            ));
        } else {
            for (&shape_dim, &tensor_dim) in self.dimensions.iter().zip(tensor.dimensions.iter()) {
                let tensor_dim = tensor_dim as i64;
                if !is_dynamic_dimension(shape_dim) && shape_dim != tensor_dim {
                    return Err(wasmtime::format_err!(
                        "input tensor dimensions do not match model: {:?} != {:?}",
                        self.dimensions,
                        tensor.dimensions
                    ));
                }
            }
        }
        if self.ty != tensor.ty {
            return Err(wasmtime::format_err!(
                "input tensor type does not match model: {:?} != {:?}",
                self.ty,
                tensor.ty
            ));
        }
        let expected = byte_count(&tensor.dimensions, tensor.ty)?;
        if tensor.data.len() != expected {
            return Err(wasmtime::format_err!(
                "input tensor has {} bytes of data but dimensions {:?} of type {:?} need {expected} bytes",
                tensor.data.len(),
                tensor.dimensions,
                tensor.ty
            ));
        }
        Ok(())
    }
}

fn convert_value_type(vt: &ValueType) -> Result<(Vec<i64>, TensorType), BackendError> {
    match vt {
        ValueType::Tensor { ty, shape, .. } => {
            let dimensions = shape.to_vec();
            let ty = (*ty).try_into()?;
            Ok((dimensions, ty))
        }
        _ => Err(BackendError::BackendAccess(wasmtime::format_err!(
            "unsupported input type: {vt:?}"
        ))),
    }
}

fn convert_i64(i: &i64) -> Result<u32, BackendError> {
    u32::try_from(*i).map_err(|d| -> BackendError {
        wasmtime::format_err!("unable to convert dimension to u32: {d}").into()
    })
}

fn dimensions_as_u32(shape: &OrtShape) -> Result<Vec<u32>, BackendError> {
    (*shape)
        .iter()
        .map(|d| if *d == -1 { Ok(1) } else { convert_i64(d) })
        .collect()
}

impl TryFrom<TensorElementType> for TensorType {
    type Error = BackendError;
    fn try_from(ty: TensorElementType) -> Result<Self, Self::Error> {
        match ty {
            TensorElementType::Float16 => Ok(TensorType::Fp16),
            TensorElementType::Float32 => Ok(TensorType::Fp32),
            TensorElementType::Float64 => Ok(TensorType::Fp64),
            TensorElementType::Bfloat16 => Ok(TensorType::Bf16),
            TensorElementType::Uint8 => Ok(TensorType::U8),
            TensorElementType::Int32 => Ok(TensorType::I32),
            TensorElementType::Int64 => Ok(TensorType::I64),
            _ => Err(BackendError::BackendAccess(wasmtime::format_err!(
                "unsupported tensor type: {ty:?}"
            ))),
        }
    }
}

fn to_input_value(slot: &TensorSlot) -> Result<[SessionInputValue<'_>; 1], BackendError> {
    match &slot.tensor {
        Some(tensor) => match tensor.ty {
            TensorType::Fp16 => to_ort_input(tensor, f16::from_le_bytes),
            TensorType::Fp32 => to_ort_input(tensor, f32::from_le_bytes),
            TensorType::Fp64 => to_ort_input(tensor, f64::from_le_bytes),
            TensorType::Bf16 => to_ort_input(tensor, bf16::from_le_bytes),
            TensorType::U8 => to_ort_input(tensor, u8::from_le_bytes),
            TensorType::I32 => to_ort_input(tensor, i32::from_le_bytes),
            TensorType::I64 => to_ort_input(tensor, i64::from_le_bytes),
        },
        None => {
            return Err(BackendError::BackendAccess(wasmtime::format_err!(
                "missing input tensor: {}",
                slot.shape.name
            )));
        }
    }
}

/// Create an ONNX session input from a tensor whose data holds little-endian
/// elements of `N` bytes each.
fn to_ort_input<'a, T, const N: usize>(
    tensor: &Tensor,
    from_le_bytes: fn([u8; N]) -> T,
) -> Result<[SessionInputValue<'a>; 1], BackendError>
where
    T: PrimitiveTensorElementType + Debug + Clone + 'static,
{
    let (elements, rest) = tensor.data.as_chunks::<N>();
    if !rest.is_empty() {
        return Err(BackendError::BackendAccess(wasmtime::format_err!(
            "input tensor data is not a whole number of {N}-byte elements"
        )));
    }
    let data: Vec<T> = elements.iter().copied().map(from_le_bytes).collect();
    let dimensions: Vec<i64> = tensor
        .dimensions
        .iter()
        .map(|d| *d as i64) // TODO: fewer conversions
        .collect();
    let ort_tensor = OrtTensor::<T>::from_array((dimensions, data)).map_err(|e| {
        BackendError::BackendAccess(wasmtime::format_err!(
            "failed to create ONNX session input: {e}"
        ))
    })?;
    Ok(inputs![ort_tensor])
}

/// Convert an ONNX session output to a wasi-nn tensor of type `ty`, the type
/// that the model declares for that output.
fn to_output_tensor(value: &DynValue, ty: TensorType) -> Result<Tensor, BackendError> {
    match ty {
        TensorType::Fp16 => from_ort_output(value, ty, f16::to_le_bytes),
        TensorType::Fp32 => from_ort_output(value, ty, f32::to_le_bytes),
        TensorType::Fp64 => from_ort_output(value, ty, f64::to_le_bytes),
        TensorType::Bf16 => from_ort_output(value, ty, bf16::to_le_bytes),
        TensorType::U8 => from_ort_output(value, ty, u8::to_le_bytes),
        TensorType::I32 => from_ort_output(value, ty, i32::to_le_bytes),
        TensorType::I64 => from_ort_output(value, ty, i64::to_le_bytes),
    }
}

/// Create a wasi-nn tensor of type `ty` from an ONNX output of element type
/// `T`. Encode each element with `to_le_bytes`.
fn from_ort_output<T, const N: usize>(
    value: &DynValue,
    ty: TensorType,
    to_le_bytes: fn(T) -> [u8; N],
) -> Result<Tensor, BackendError>
where
    T: PrimitiveTensorElementType + Copy,
{
    let (shape, elements) = value.try_extract_tensor::<T>()?;
    Ok(Tensor {
        dimensions: dimensions_as_u32(shape)?,
        ty,
        data: elements.iter().copied().flat_map(to_le_bytes).collect(),
    })
}

/// Return the number of bytes in a tensor of type `ty` with the given
/// dimensions.
fn byte_count(dimensions: &[u32], ty: TensorType) -> wasmtime::Result<usize> {
    dimensions
        .iter()
        .try_fold(bytes_per_element(ty), |count, d| {
            count.checked_mul(usize::try_from(*d).ok()?)
        })
        .ok_or_else(|| wasmtime::format_err!("tensor dimensions are too large: {dimensions:?}"))
}

/// Return the size in bytes of one element of type `ty`.
fn bytes_per_element(ty: TensorType) -> usize {
    match ty {
        TensorType::U8 => 1,
        TensorType::Fp16 | TensorType::Bf16 => 2,
        TensorType::Fp32 | TensorType::I32 => 4,
        TensorType::Fp64 | TensorType::I64 => 8,
    }
}

/// Returns whether the dimension is dynamic.
///
/// ONNX uses [dimensional variables] (i.e., name strings) to indicate that the
/// value of a tensor dimension is user-defined, not fixed by the model. This is
/// useful for batching up several inference requests, e.g. When `ort` returns a
/// dimension of this kind, though, it uses `-1` to indicate that the dimension
/// is dynamic.
///
/// [dimensional variables]:
///     https://onnx.ai/onnx/repo-docs/IR.html#static-tensor-shapes
fn is_dynamic_dimension(d: i64) -> bool {
    d == -1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Make an input slot that holds a tensor with the given type,
    /// dimensions, and data.
    fn input_slot(ty: TensorType, dimensions: Vec<u32>, data: Vec<u8>) -> TensorSlot {
        TensorSlot {
            shape: Shape {
                name: "input".to_string(),
                dimensions: dimensions.iter().map(|d| i64::from(*d)).collect(),
                ty,
            },
            tensor: Some(Tensor::new(dimensions, ty, data)),
        }
    }

    /// Encode `values` with `to_le_bytes` and convert them to an ONNX input
    /// of type `ty`. Then check that the input has the same shape and values.
    fn check_conversion<T, const N: usize>(
        ty: TensorType,
        values: &[T],
        to_le_bytes: fn(T) -> [u8; N],
    ) where
        T: PrimitiveTensorElementType + Copy + PartialEq + Debug,
    {
        let len = u32::try_from(values.len()).unwrap();
        let data = values.iter().flat_map(|v| to_le_bytes(*v)).collect();
        let slot = input_slot(ty, vec![1, len], data);
        let [input] = to_input_value(&slot).unwrap();
        let (shape, elements) = input.try_extract_tensor::<T>().unwrap();
        assert_eq!(shape.to_vec(), [1, i64::from(len)]);
        assert_eq!(elements, values);
    }

    #[test]
    fn to_input_value_keeps_values_exact() {
        // `0.1` and `2^53 + 1` change if the data goes through a narrower type.
        check_conversion(
            TensorType::Fp16,
            &[f16::MIN, f16::from_f32(-1.5), f16::from_f32(0.1), f16::MAX],
            f16::to_le_bytes,
        );
        check_conversion(
            TensorType::Fp32,
            &[f32::MIN, -1.5, 0.1, f32::MAX],
            f32::to_le_bytes,
        );
        check_conversion(
            TensorType::Fp64,
            &[f64::MIN, -1.5, 0.1, f64::MAX],
            f64::to_le_bytes,
        );
        check_conversion(
            TensorType::Bf16,
            &[
                bf16::MIN,
                bf16::from_f32(-1.5),
                bf16::from_f32(0.1),
                bf16::MAX,
            ],
            bf16::to_le_bytes,
        );
        check_conversion(TensorType::U8, &[0, 1, 254, u8::MAX], u8::to_le_bytes);
        check_conversion(
            TensorType::I32,
            &[i32::MIN, -1, 0, i32::MAX],
            i32::to_le_bytes,
        );
        check_conversion(
            TensorType::I64,
            &[i64::MIN, -1, (1 << 53) + 1, i64::MAX],
            i64::to_le_bytes,
        );
    }

    #[test]
    fn to_input_value_rejects_bad_tensors() {
        // A partial element after the last whole one is an error, not data to drop.
        let slot = input_slot(TensorType::I64, vec![1], vec![0; 9]);
        assert!(to_input_value(&slot).is_err());
    }

    /// Convert an ONNX tensor that holds `values` to a wasi-nn tensor of type
    /// `ty`. Then check that the result has the same shape and values.
    fn check_output<T, const N: usize>(ty: TensorType, values: &[T], to_le_bytes: fn(T) -> [u8; N])
    where
        T: PrimitiveTensorElementType + Copy + Debug + 'static,
    {
        let len = values.len();
        let shape = vec![1, i64::try_from(len).unwrap()];
        let value = OrtTensor::<T>::from_array((shape, values.to_vec()))
            .unwrap()
            .into_dyn();
        let tensor = to_output_tensor(&value, ty).unwrap();
        assert_eq!(tensor.dimensions, [1, u32::try_from(len).unwrap()]);
        assert_eq!(tensor.ty, ty);
        let expected: Vec<u8> = values.iter().copied().flat_map(to_le_bytes).collect();
        assert_eq!(tensor.data, expected);
    }

    #[test]
    fn to_output_tensor_keeps_values_exact() {
        // `0.1` and `2^53 + 1` change if the data goes through a narrower type.
        check_output(
            TensorType::Fp16,
            &[f16::MIN, f16::from_f32(-1.5), f16::from_f32(0.1), f16::MAX],
            f16::to_le_bytes,
        );
        check_output(
            TensorType::Fp32,
            &[f32::MIN, -1.5, 0.1, f32::MAX],
            f32::to_le_bytes,
        );
        check_output(
            TensorType::Fp64,
            &[f64::MIN, -1.5, 0.1, f64::MAX],
            f64::to_le_bytes,
        );
        check_output(
            TensorType::Bf16,
            &[
                bf16::MIN,
                bf16::from_f32(-1.5),
                bf16::from_f32(0.1),
                bf16::MAX,
            ],
            bf16::to_le_bytes,
        );
        check_output(TensorType::U8, &[0, 1, 254, u8::MAX], u8::to_le_bytes);
        check_output(
            TensorType::I32,
            &[i32::MIN, -1, 0, i32::MAX],
            i32::to_le_bytes,
        );
        check_output(
            TensorType::I64,
            &[i64::MIN, -1, (1 << 53) + 1, i64::MAX],
            i64::to_le_bytes,
        );
    }

    #[test]
    fn to_output_tensor_rejects_wrong_types() {
        let f32_value = OrtTensor::<f32>::from_array((vec![1], vec![0.0]))
            .unwrap()
            .into_dyn();
        // The element type must match the declared type, even at the same width.
        assert!(to_output_tensor(&f32_value, TensorType::I32).is_err());

        let f16_value = OrtTensor::<f16>::from_array((vec![1], vec![f16::ZERO]))
            .unwrap()
            .into_dyn();
        assert!(to_output_tensor(&f16_value, TensorType::Bf16).is_err());
    }
}

use crate::kernel::memory_order::in_memory_order;
use crate::{
    kernel::utils::address_type,
    ops::{max_vector_size, numeric::empty_device_dtype},
    tensor::CubeTensor,
};
use burn_backend::TensorMetadata;
use burn_backend::cubecl::dtype_to_storage_type;
use cubecl::{
    calculate_cube_count_elemwise,
    prelude::*,
    std::tensor::layout::linear::{LinearView, LinearViewMut},
};

pub(crate) trait FloatUnaryOpFamily: 'static + Send + Sync {
    type Options: LaunchArg;
    type Unary<F: Float, N: Size>: FloatUnaryOp<F, N, Options = Self::Options>;
}

#[cube]
pub(crate) trait FloatUnaryOp<F: Float, N: Size>: 'static + Send + Sync {
    type Options: LaunchArg;

    fn execute(input: Vector<F, N>, options: &Self::Options) -> Vector<F, N>;
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn unary_float<F: Float, N: Size, O: FloatUnaryOpFamily>(
    input: LinearView<'_, Vector<F, N>>,
    mut output: LinearViewMut<'_, Vector<F, N>>,
    options: &O::Options,
    #[define(F)] _dtype: ElemType,
) {
    if !output.is_in_bounds(ABSOLUTE_POS) {
        terminate!();
    }

    output.write(
        ABSOLUTE_POS,
        O::Unary::<F, N>::execute(input.read(ABSOLUTE_POS), options),
    );
}

pub(crate) fn launch_unary_float<O, Args>(tensor: CubeTensor, args: Args) -> CubeTensor
where
    // Magic fix for lifetime, the closure is supposed to capture everything required to create the
    // argument.
    for<'a> Args: FnOnce(&'a ()) -> RuntimeArg<O::Options>,
    O: FloatUnaryOpFamily,
{
    let output_shape = tensor.shape();
    in_memory_order([tensor], output_shape, |[tensor], shape_out| {
        let vector_size = max_vector_size(&tensor);

        let client = tensor.client.clone();
        let num_elems = tensor.meta.num_elements();

        let working_units = num_elems / vector_size as usize;
        let cube_dim = CubeDim::new(&tensor.client, working_units);
        let cube_count = calculate_cube_count_elemwise(&tensor.client, working_units, cube_dim);
        let dtype = tensor.dtype;

        unsafe {
            if tensor.can_mut() && tensor.is_nonoverlapping() {
                unary_float::launch_unchecked::<O>(
                    &client,
                    cube_count,
                    cube_dim,
                    address_type!(tensor),
                    vector_size,
                    tensor.clone().into_linear_view(),
                    tensor.as_linear_view_alias(0),
                    args(&()),
                    dtype_to_storage_type(dtype),
                );

                tensor
            } else {
                let output = empty_device_dtype(
                    tensor.client.clone(),
                    tensor.device.clone(),
                    shape_out,
                    tensor.dtype,
                );

                unary_float::launch_unchecked::<O>(
                    &client,
                    cube_count,
                    cube_dim,
                    address_type!(tensor, output),
                    vector_size,
                    tensor.into_linear_view(),
                    output.clone().into_linear_view(),
                    args(&()),
                    dtype_to_storage_type(dtype),
                );

                output
            }
        }
    })
}

/// Use comptime enum to implement all unary operations that don't have any input argument in the
/// kernel definition.
pub(crate) mod unary_basic {
    use cubecl::num_traits::{One, Zero};

    use super::*;

    pub(crate) fn launch<Args>(tensor: CubeTensor, args: Args) -> CubeTensor
    where
        for<'a> Args: FnOnce(&'a ()) -> BasicFloatUnaryKind,
    {
        launch_unary_float::<BasicFloatUnary, _>(tensor, |input| {
            BasicFloatUnaryOptionsLaunch::new(args(input))
        })
    }

    #[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
    pub enum BasicFloatUnaryKind {
        Exp,
        Log,
        Log1p,
        Sqrt,
        Abs,
        Sign,
        ArcCos,
        ArcCosh,
        ArcSin,
        ArcSinh,
        ArcTan,
        ArcTanh,
        Cos,
        Cosh,
        Sin,
        Sinh,
        Tan,
        Tanh,
        Round,
        Floor,
        Ceil,
        Trunc,
        Erf,
        Recip,
        Gelu,
        Sigmoid,
    }

    #[derive(CubeLaunch, CubeType)]
    struct BasicFloatUnaryOptions {
        #[cube(comptime)]
        kind: BasicFloatUnaryKind,
    }
    struct BasicFloatUnary;

    #[cube]
    impl<F: Float, N: Size> FloatUnaryOp<F, N> for BasicFloatUnary {
        type Options = BasicFloatUnaryOptions;

        fn execute(input: Vector<F, N>, options: &Self::Options) -> Vector<F, N> {
            match comptime![options.kind] {
                BasicFloatUnaryKind::Exp => Vector::exp(input),
                BasicFloatUnaryKind::Log => Vector::ln(input),
                BasicFloatUnaryKind::Log1p => Vector::log1p(input),
                BasicFloatUnaryKind::Sqrt => Vector::sqrt(input),
                BasicFloatUnaryKind::Abs => Vector::abs(input),
                BasicFloatUnaryKind::Sign => {
                    let zero = Vector::zero();
                    let one = Vector::one();
                    let minus_one = Vector::new(F::new(-1.0));

                    let is_positive = input.greater_than(&zero);
                    let is_negative = input.less_than(&zero);
                    let sign = select_many(is_negative, minus_one, zero);

                    select_many(is_positive, one, sign)
                }
                BasicFloatUnaryKind::Cos => Vector::cos(input),
                BasicFloatUnaryKind::Sin => Vector::sin(input),
                BasicFloatUnaryKind::Tan => Vector::tan(input),
                BasicFloatUnaryKind::Cosh => Vector::cosh(input),
                BasicFloatUnaryKind::Sinh => Vector::sinh(input),
                BasicFloatUnaryKind::Tanh => Vector::tanh(input),
                BasicFloatUnaryKind::Round => Vector::round(input),
                BasicFloatUnaryKind::Floor => Vector::floor(input),
                BasicFloatUnaryKind::Ceil => Vector::ceil(input),
                BasicFloatUnaryKind::Trunc => Vector::trunc(input),
                BasicFloatUnaryKind::Erf => Vector::erf(input),
                BasicFloatUnaryKind::Recip => Vector::recip(input),
                BasicFloatUnaryKind::ArcCos => Vector::acos(input),
                BasicFloatUnaryKind::ArcCosh => acosh_vector(input),
                BasicFloatUnaryKind::ArcSin => {
                    select_many(Vector::is_nan(input), input, Vector::asin(input))
                }
                BasicFloatUnaryKind::ArcSinh => asinh_vector(input),
                BasicFloatUnaryKind::ArcTan => Vector::atan(input),
                BasicFloatUnaryKind::ArcTanh => Vector::atanh(input),
                BasicFloatUnaryKind::Gelu => {
                    let dtype = elem_type_of::<F>().comptime();
                    let define!(C) = comptime!(match dtype {
                        ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
                        _ => ElemType::Float(cubecl::ir::FloatKind::F32),
                    });

                    let x = Vector::<C, N>::cast_from(input);
                    let half = Vector::<C, N>::new(<C as Float>::new(0.5));
                    let one = Vector::<C, N>::new(<C as Float>::new(1.0));
                    let inv_sqrt2 =
                        Vector::<C, N>::new(<C as Float>::new(core::f64::consts::FRAC_1_SQRT_2));
                    let y = half * x * (one + Vector::erf(x * inv_sqrt2));
                    Vector::<F, N>::cast_from(y)
                }
                BasicFloatUnaryKind::Sigmoid => {
                    let dtype = elem_type_of::<F>().comptime();
                    let define!(C) = comptime!(match dtype {
                        ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
                        _ => ElemType::Float(cubecl::ir::FloatKind::F32),
                    });

                    let x = Vector::<C, N>::cast_from(input);
                    let one = Vector::<C, N>::new(<C as Float>::new(1.0));
                    let y = one / (one + Vector::exp(-x));
                    Vector::<F, N>::cast_from(y)
                }
            }
        }
    }

    /// Above this magnitude `sqrt(x * x + 1)` rounds to `|x|` in f32 and f64, so `asinh` and
    /// `acosh` equal `ln(2|x|)`.
    const ASINH_ACOSH_LARGE: f64 = 268_435_456.0; // 2^28
    /// Below this magnitude `asinh(x)` rounds to `x` in f32 and f64.
    const ASINH_SMALL: f64 = 1.0 / 4096.0; // 2^-12

    /// `asinh` with NaN propagation and no overflow or underflow at the ends of the range. Some
    /// targets (Mesa Vulkan drivers for example) lower `asinh` to `ln(x + sqrt(x * x + 1))`, which
    /// returns 0 for NaN, overflows to inf once `x * x` does and rounds tiny inputs to 0. Computed in
    /// at least f32 so f16 inputs do not overflow at `|x| > 256`.
    #[cube]
    fn asinh_vector<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
        let dtype = elem_type_of::<F>().comptime();
        let define!(C) = comptime!(match dtype {
            ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
            _ => ElemType::Float(cubecl::ir::FloatKind::F32),
        });

        let x = Vector::<C, N>::cast_from(input);
        let abs = Vector::abs(x);
        let large = abs.greater_than(&Vector::new(<C as Float>::new(ASINH_ACOSH_LARGE)));
        let small = abs.less_than(&Vector::new(<C as Float>::new(ASINH_SMALL)));
        let ln_2 = Vector::<C, N>::new(<C as Float>::new(core::f64::consts::LN_2));

        let large_abs = Vector::ln(abs) + ln_2;
        let large_y = select_many(x.less_than(&Vector::zero()), -large_abs, large_abs);
        let y = select_many(large, large_y, Vector::asinh(x));
        let y = select_many(small, x, y);
        let y = select_many(Vector::is_nan(x), x, y);
        Vector::<F, N>::cast_from(y)
    }

    /// `acosh` with NaN propagation and no overflow for large inputs. See [`asinh_vector`].
    #[cube]
    fn acosh_vector<F: Float, N: Size>(input: Vector<F, N>) -> Vector<F, N> {
        let dtype = elem_type_of::<F>().comptime();
        let define!(C) = comptime!(match dtype {
            ElemType::Float(cubecl::ir::FloatKind::F64) => dtype,
            _ => ElemType::Float(cubecl::ir::FloatKind::F32),
        });

        let x = Vector::<C, N>::cast_from(input);
        let large = x.greater_than(&Vector::new(<C as Float>::new(ASINH_ACOSH_LARGE)));
        let ln_2 = Vector::<C, N>::new(<C as Float>::new(core::f64::consts::LN_2));
        let nan = Vector::<C, N>::new(<C as Float>::new(f64::NAN));

        let y = select_many(large, Vector::ln(x) + ln_2, Vector::acosh(x));
        // Out of the domain, including NaN.
        let y = select_many(x.greater_equal(&Vector::one()), y, nan);
        Vector::<F, N>::cast_from(y)
    }

    impl FloatUnaryOpFamily for BasicFloatUnary {
        type Options = BasicFloatUnaryOptions;
        type Unary<F: Float, N: Size> = Self;
    }
}

use super::*;
use burn_tensor::{DType, TensorData};

#[test]
fn should_support_neg_ops_int() {
    let tensor = TestTensorInt::<2>::from([[0, -1, 2], [3, -4, 5]]);

    tensor
        .neg()
        .into_data()
        .assert_eq(&TensorData::from([[0, 1, -2], [-3, 4, -5]]), false);
}

#[test]
fn should_wrap_neg_ops_unsigned() {
    let device = burn_tensor::Device::default();
    if !device.supports_dtype(DType::U32) {
        return;
    }
    let tensor = TestTensorInt::<1>::from_data([0u32, 1, 2, u32::MAX], (&device, DType::U32));

    tensor
        .neg()
        .into_data()
        .assert_eq(&TensorData::from([0u32, u32::MAX, u32::MAX - 1, 1]), false);
}

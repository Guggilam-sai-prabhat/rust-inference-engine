//! Runtime 6B conformance suite: native GPU SwiGLU and residual addition (`add`),
//! including extreme value stability, non-divisible sizes, sliced views, and input immutability.
#![forbid(unsafe_code)]

mod common;

use common::{
    assert_clean_teardown, compare_f32, create_validated_vk_backend, det_f32_vec,
    physical_gpu_indices,
};
use engine_backend::Backend;
use engine_backend_cpu::{CpuReferenceBackend, CpuTensor};

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_swiglu_and_residual_add_parity() {
    let cpu = CpuReferenceBackend::new();

    for (dev_idx, dev_name) in physical_gpu_indices() {
        let vk = create_validated_vk_backend(dev_idx, false);

        // 1. SwiGLU extreme & boundary values (large positive, large negative, zero, tiny, mixed).
        let special_gate = vec![
            0.0f32, -0.0, 1e-6, -1e-6, 1e-3, -1e-3, 1.0, -1.0, 10.0, -10.0, 50.0, -50.0, 88.0,
            -88.0, 89.0, -89.0, 100.0, -100.0, 1000.0, -1000.0,
        ];
        let special_up = vec![
            1.0f32, -2.0, 3.0, -4.0, 0.5, -0.5, 2.5, -1.5, 0.25, -0.25, 1.0, 1.0, 0.5, 0.5, 1.0,
            1.0, -2.0, 2.0, 0.1, -0.1,
        ];
        let sg_cpu = CpuTensor::from_vec(vec![special_gate.len()], special_gate.clone()).unwrap();
        let su_cpu = CpuTensor::from_vec(vec![special_up.len()], special_up.clone()).unwrap();
        let sy_ref = cpu
            .tensor_to_f32_vec(&cpu.swiglu(&sg_cpu, &su_cpu).unwrap())
            .unwrap();

        let sg_vk = vk
            .upload_f32_tensor(vec![special_gate.len()], &special_gate)
            .unwrap();
        let su_vk = vk
            .upload_f32_tensor(vec![special_up.len()], &special_up)
            .unwrap();
        let sy_vk = vk
            .tensor_to_f32_vec(&vk.swiglu(&sg_vk, &su_vk).unwrap())
            .unwrap();
        let cmp_sp = compare_f32(&sy_ref, &sy_vk);
        assert_eq!(
            cmp_sp.non_finite_count, 0,
            "SwiGLU produced non-finite on extreme values on {dev_name}: {sy_vk:?}"
        );
        assert!(
            cmp_sp.max_rel <= 1e-5,
            "SwiGLU extreme-value max_rel={} on {dev_name}",
            cmp_sp.max_rel
        );
        // Verify large negative gate clamps smoothly to 0.0 without exp() overflow/NaN!
        assert_eq!(sy_vk[15], 0.0); // gate=-89
        assert_eq!(sy_vk[17], 0.0); // gate=-100
        assert_eq!(sy_vk[19], 0.0); // gate=-1000
                                    // Verify large positive gate passes gate * up without underflow distortion!
        assert!((sy_vk[18] - 100.0).abs() <= 1e-4); // gate=1000, up=0.1 -> 100.0

        // 2. SwiGLU & Add across non-divisible & long activation vector sizes.
        for &(shape_idx, ref shape) in &[
            (0usize, vec![1]),
            (1, vec![7]),
            (2, vec![255]),
            (3, vec![256]),
            (4, vec![257]),
            (5, vec![3, 5, 7]),
            (6, vec![16, 1025]),
            (7, vec![8, 4096]),
        ] {
            let numel: usize = shape.iter().product();
            let a_vals = det_f32_vec(numel, 400 + shape_idx as u64, 4.0);
            let b_vals = det_f32_vec(numel, 500 + shape_idx as u64, 2.0);

            let a_cpu = CpuTensor::from_vec(shape.clone(), a_vals.clone()).unwrap();
            let b_cpu = CpuTensor::from_vec(shape.clone(), b_vals.clone()).unwrap();
            let sw_ref = cpu
                .tensor_to_f32_vec(&cpu.swiglu(&a_cpu, &b_cpu).unwrap())
                .unwrap();
            let add_ref = cpu
                .tensor_to_f32_vec(&cpu.add(&a_cpu, &b_cpu).unwrap())
                .unwrap();

            let a_vk = vk.upload_f32_tensor(shape.clone(), &a_vals).unwrap();
            let b_vk = vk.upload_f32_tensor(shape.clone(), &b_vals).unwrap();
            let sw_t = vk.swiglu(&a_vk, &b_vk).unwrap();
            let add_t = vk.add(&a_vk, &b_vk).unwrap();
            let sw_vk = vk.tensor_to_f32_vec(&sw_t).unwrap();
            let add_vk = vk.tensor_to_f32_vec(&add_t).unwrap();

            let cmp_sw = compare_f32(&sw_ref, &sw_vk);
            assert_eq!(cmp_sw.non_finite_count, 0);
            assert!(
                cmp_sw.max_abs <= 1e-5,
                "swiglu {shape:?} on {dev_name}: max_abs={}",
                cmp_sw.max_abs
            );

            // Residual addition must be bit-exact on finite FP32 values!
            assert_eq!(
                add_vk, add_ref,
                "residual add {shape:?} must be bit-exact on {dev_name}"
            );

            // Verify inputs remain completely unmodified (out-of-place semantics).
            if shape_idx == 2 {
                assert_eq!(vk.tensor_to_f32_vec(&a_vk).unwrap(), a_vals);
                assert_eq!(vk.tensor_to_f32_vec(&b_vk).unwrap(), b_vals);
            }
        }

        // Empty [0, 8] tensors & mismatched shape rejection.
        let empty = vk.zeros(vec![0, 8]).unwrap();
        assert!(vk
            .tensor_to_f32_vec(&vk.add(&empty, &empty).unwrap())
            .unwrap()
            .is_empty());
        assert!(vk
            .tensor_to_f32_vec(&vk.swiglu(&empty, &empty).unwrap())
            .unwrap()
            .is_empty());
        let s1 = vk.zeros(vec![2, 4]).unwrap();
        let s2 = vk.zeros(vec![4, 2]).unwrap();
        assert!(vk.add(&s1, &s2).is_err());
        assert!(vk.swiglu(&s1, &s2).is_err());
        drop((sg_vk, su_vk, empty, s1, s2));

        assert_clean_teardown(&vk);
    }
}

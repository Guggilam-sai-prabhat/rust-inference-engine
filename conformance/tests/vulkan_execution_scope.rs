//! Runtime 6B conformance suite: explicit execution scopes, overlapping-scope
//! rejection, cancellation & tensor invalidation, automatic dispatch-watermark
//! batch splitting with cross-submission dependencies, early resource dropping
//! (both after recording AND after submission), and bounded activation pool reuse.
#![forbid(unsafe_code)]

mod common;

use common::{assert_clean_teardown, det_dense_weight_bytes, det_f32_vec, physical_gpu_indices};
use engine_backend::Backend;
use engine_backend_vk::{
    VkBackend, VkBackendConfig, VkBackendError, VkDeviceSelector, VkInstanceContext,
    VkTensorReadiness, VkValidationConfig,
};
use engine_tensor::DType;

#[test]
#[ignore = "physical Vulkan GPU qualification test; run explicitly with -- --ignored"]
fn hw_vulkan_execution_scopes_watermark_early_drop_and_recycling() {
    for (dev_idx, dev_name) in physical_gpu_indices() {
        let mut cfg = VkBackendConfig::default()
            .with_device(VkDeviceSelector::Index(dev_idx))
            .with_max_batch_dispatches(3)
            .with_max_activation_pool_bytes(4 * 1024 * 1024);
        if VkInstanceContext::is_validation_layer_available() {
            cfg.validation = VkValidationConfig::enabled_with_sync();
        }
        let vk = VkBackend::try_new(cfg).expect("create VkBackend");

        // 1. Overlapping explicit execution scope returns ExecutionScopeConflict.
        {
            let scope1 = vk.begin_execution_scope().unwrap();
            assert!(vk.has_active_explicit_scope());
            let conflict = vk.begin_execution_scope();
            assert!(matches!(
                conflict,
                Err(VkBackendError::ExecutionScopeConflict(_))
            ));
            let _ = scope1.finish().unwrap();
            assert!(!vk.has_active_explicit_scope());
        }

        // 2. Scope cancellation (explicit cancel & implicit Drop) discards unsubmitted work,
        //    invalidates unpublished tensors, and allows subsequent independent scopes cleanly.
        {
            let a = vk.upload_f32_tensor(vec![64], &vec![2.0f32; 64]).unwrap();
            let b = vk.upload_f32_tensor(vec![64], &vec![3.0f32; 64]).unwrap();
            let subs_before = vk.scope_stats().batches_submitted;

            let scope = vk.begin_execution_scope().unwrap();
            let doomed = vk.add(&a, &b).unwrap();
            assert_eq!(doomed.readiness(), VkTensorReadiness::Recorded);
            assert!(vk.has_pending_unsubmitted_work());
            scope.cancel();

            assert!(!vk.has_active_explicit_scope());
            assert!(!vk.has_pending_unsubmitted_work());
            assert_eq!(vk.scope_stats().batches_submitted, subs_before);
            assert!(doomed.is_invalidated());
            assert_eq!(doomed.readiness(), VkTensorReadiness::Invalidated);
            // Attempting to consume or read back an invalidated tensor MUST fail cleanly!
            assert!(vk.add(&doomed, &a).is_err());
            assert!(vk.tensor_to_f32_vec(&doomed).is_err());

            // Implicit Drop of an unfinished scope also cancels cleanly!
            let doomed2 = {
                let _unsubmitted = vk.begin_execution_scope().unwrap();
                vk.add(&a, &b).unwrap()
            };
            assert!(doomed2.is_invalidated());
            assert!(vk.tensor_to_f32_vec(&doomed2).is_err());

            // Subsequent independent scope succeeds and yields exact output!
            let scope_ok = vk.begin_execution_scope().unwrap();
            let ok = vk.add(&a, &b).unwrap();
            let _ = scope_ok.finish().unwrap();
            let vals = vk.tensor_to_f32_vec(&ok).unwrap();
            assert!(vals.iter().all(|&v| v == 5.0));
        }

        // 3. Automatic batch splitting at dispatch watermark (max_batch_dispatches = 3):
        //    Record 8 chained adds inside ONE explicit scope -> splits into multiple submissions
        //    with cross-submission dependencies and exact final sum (1.0 + 8 * 2.0 = 17.0)!
        {
            let pre = vk.scope_stats();
            let base = vk.upload_f32_tensor(vec![512], &vec![1.0f32; 512]).unwrap();
            let inc = vk.upload_f32_tensor(vec![512], &vec![2.0f32; 512]).unwrap();

            let scope = vk.begin_execution_scope().unwrap();
            let mut cur = base;
            for _ in 0..8 {
                cur = vk.add(&cur, &inc).unwrap();
            }
            let _ = scope.finish().unwrap();
            let out = vk.tensor_to_f32_vec(&cur).unwrap();
            assert!(
                out.iter().all(|&v| v == 17.0),
                "split-batch chained add failed on {dev_name}: got {}",
                out[0]
            );
            let post = vk.scope_stats();
            assert!(
                post.auto_flushes_dispatch_watermark - pre.auto_flushes_dispatch_watermark >= 2,
                "expected dispatch watermark auto-flushes >= 2 on {dev_name}"
            );
            assert!(
                post.cross_submission_dependencies - pre.cross_submission_dependencies >= 1,
                "expected cross-submission dependency chaining on {dev_name}"
            );
        }

        // 4. Early resource drop AFTER recording (before submission) AND AFTER submission:
        //    Drop input tensor, weight handle, intermediate tensors, and clear pipeline cache
        //    while recorded commands are still unsubmitted -> finish & readback must succeed!
        {
            let w_bytes = det_dense_weight_bytes(DType::F16, 128 * 128, 77, 0.125);
            let w = vk
                .upload_dense_weight(DType::F16, vec![128, 128], w_bytes.clone())
                .unwrap();
            let x_vals = det_f32_vec(128, 78, 0.5);
            let x = vk.upload_f32_tensor(vec![1, 128], &x_vals).unwrap();

            let scope = vk.begin_execution_scope().unwrap();
            let y1 = vk.matvec(&x, &w).unwrap();
            let y2 = vk.add(&y1, &x).unwrap();
            // Drop ALL inputs, weights, intermediates, and clear cached pipelines BEFORE submit!
            drop(x);
            drop(w);
            drop(y1);
            vk.context().pipeline_registry().clear_cache();
            assert!(
                vk.context().memory_stats().recorded_unsubmitted_bytes > 0,
                "recorded-but-unsubmitted buffers must remain retained after external drop"
            );
            let _ = scope.finish().unwrap();
            let res = vk.tensor_to_f32_vec(&y2).unwrap();
            assert_eq!(res.len(), 128);
            assert!(res.iter().all(|v| v.is_finite()));

            // Also test dropping output tensor immediately after submission (before completion)!
            let w2 = vk
                .upload_dense_weight(DType::F16, vec![128, 128], w_bytes)
                .unwrap();
            let x2 = vk.upload_f32_tensor(vec![1, 128], &x_vals).unwrap();
            let scope2 = vk.begin_execution_scope().unwrap();
            let out_dropped = vk.matvec(&x2, &w2).unwrap();
            let sub = scope2.finish().unwrap();
            drop(w2);
            drop(x2);
            drop(out_dropped);
            if let Some(s) = sub {
                let _ = s.wait().unwrap();
            }
        }

        // 5. Bounded activation pool recycling without aliasing.
        {
            vk.synchronize().unwrap();
            let x = vk
                .upload_f32_tensor(vec![1024], &vec![1.0f32; 1024])
                .unwrap();
            let y = vk
                .upload_f32_tensor(vec![1024], &vec![2.0f32; 1024])
                .unwrap();
            for iter in 0..8 {
                let scope = vk.begin_execution_scope().unwrap();
                let z = vk.add(&x, &y).unwrap();
                let _ = scope.finish().unwrap();
                let vals = vk.tensor_to_f32_vec(&z).unwrap();
                assert!(vals.iter().all(|&v| v == 3.0), "iter {iter} aliasing bug");
                // Dropping `z` after completion returns its exclusively idle buffer to the pool!
            }
            let pool = vk.activation_pool_stats();
            assert!(
                pool.pool_hits >= 4,
                "expected activation pool reuse hits >= 4 on {dev_name}, got {}",
                pool.pool_hits
            );
            assert!(pool.pooled_bytes <= pool.max_pool_bytes);
            drop((x, y));
        }

        assert_clean_teardown(&vk);
    }
}

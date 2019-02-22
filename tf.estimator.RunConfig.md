[tf.estimator.RunConfig](https://www.tensorflow.org/api_docs/python/tf/estimator/RunConfig)  
Estimator에서 실행을 구체화 한다. 

몇가지 필요한 인수 정리  
`save_summary_steps`: 아직 summary 기능을 잘 사용하지 않아 잘 모르겠다. 텐서보드에 사용되는 것 정도까지만 알고 있다.**(추후정리)**
  
`save_checkpoints_steps`: 몇 스텝 마다 ckpt를 저장할 건지 정의한다.   
  
`save_checkpoints_secs`: 몇 초마다 ckpt를 저장한 건지 정의한다.  
(save_checkpoints_steps와 양립할 수 없다. 7200으로 설정되어 있었는데, 시간이 지나도 ckpt가 저장되지 않아 애먹었다. step 마다 저장하는게 아직은 속편하다.)  
    
`keep_checkpoint_max`: ckpt를 저장할 디렉토리에 ckpt를 몇 개 까지 저장할 건지 설정한다.  
  
`log_step_count_steps`: 경과를 보여줄때 몇 스텝마다 결과를 보여줄 건지 정한다.  
  
`session_config`: 세션 설정이다. 값으로 들어가는 tf.ConfigProto(~~~)에 `intra_op_parallelism_threads`, `inter_op_parallelism_threads` 등 어려운 개념이 들어간다. **(추후 정리)**

```python
#Line: 408 ~ 425
def main(_):
    # Using the Winograd non-fused algorithms provides a small performance boost.
    os.environ['TF_ENABLE_WINOGRAD_NONFUSED'] = '1'

    gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=FLAGS.gpu_memory_fraction)
    config = tf.ConfigProto(allow_soft_placement=True, log_device_placement=False, intra_op_parallelism_threads=FLAGS.num_cpu_threads, inter_op_parallelism_threads=FLAGS.num_cpu_threads, gpu_options=gpu_options)

    num_gpus = validate_batch_size_for_multi_gpu(FLAGS.batch_size)

    # Set up a RunConfig to only save checkpoints once per training cycle.
    run_config = tf.estimator.RunConfig().replace(
                                        save_checkpoints_secs=FLAGS.save_checkpoints_secs).replace(
                                        save_checkpoints_steps=None).replace(
                                        save_summary_steps=FLAGS.save_summary_steps).replace(
                                        keep_checkpoint_max=5).replace(
                                        tf_random_seed=FLAGS.tf_random_seed).replace(
                                        log_step_count_steps=FLAGS.log_every_n_steps).replace(
                                        session_config=config)
```
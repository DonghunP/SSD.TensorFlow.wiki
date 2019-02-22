train_ssd에는 3가지 Loss가 등장한다.
1. **cls_loss**: 분류 결과로 인한 오차를 계산. [cls_pred]()와 [flaten_cls_targets]()를 비교한다. 손실함수는 '크로스 엔트로피'를 이용하였다.  
2. **loc_loss**: 예측한 박스 결과와 GT간의 오차를 계산. [location_pred]()와 [flaten_loc_targets]()를 비교한다. 손실함수는 l1_Smooth를 이용하였다.  
3. **l2_loss_vars**: 논문에 나와있지 않는 부분인데, 학습가능한 변수들 `tf.trainable_variables()`을 찾아서 배치놈(_bn)변수가 아닌 것들 중에, `conv4_3_scale`에 포함되지 않는 것들을 `l2_loss_vars`에 포함한다. `conv4_3_scale`에 포함되는 것은 0.1을 곱해서 `l2_loss_vars`에 포함한다. l2_loss_vars는 `weight_decay`를 곱해 `total_loss`에 더해준다. 

새롭게 알게된 점
1. `tf.app.flags.DEFINE_float('weight_decay', 5e-4, 'The weight decay on the model weights.') ~~~ FLAGS = tf.app.flags.FLAGS` 가 선언되어 있다고 하자. 그러면 코드 상에서 params['weight_decay']로 참조할 수 있다. 즉 params이라는 이름의 딕셔너리로 파라미터 들이 저장된다.

  
```python
    if mode == tf.estimator.ModeKeys.PREDICT: # 예측시에는 `tf.estimator.EstimatorSpec`가 여기서 리턴되며 ssd_model_fn이 종료된다.  
        return tf.estimator.EstimatorSpec(mode=mode, predictions=predictions)
    
    # 이하 학습시에만 적용되는 코드  
    # Calculate loss, which includes softmax cross entropy and L2 regularization.
    #cross_entropy = tf.cond(n_positives > 0, lambda: tf.losses.sparse_softmax_cross_entropy(labels=flaten_cls_targets, logits=cls_pred), lambda: 0.)# * (params['negative_ratio'] + 1.)
    #flaten_cls_targets=tf.Print(flaten_cls_targets, [flaten_loc_targets],summarize=50000)
    cross_entropy = tf.losses.sparse_softmax_cross_entropy(labels=flaten_cls_targets, logits=cls_pred) * (params['negative_ratio'] + 1.)  # <-------(1) cls_loss : cls_pred vs flatten_cls_targets

    # Create a tensor named cross_entropy for logging purposes.
    tf.identity(cross_entropy, name='cross_entropy_loss')
    tf.summary.scalar('cross_entropy_loss', cross_entropy)

    #loc_loss = tf.cond(n_positives > 0, lambda: modified_smooth_l1(location_pred, tf.stop_gradient(flaten_loc_targets), sigma=1.), lambda: tf.zeros_like(location_pred))
    loc_loss = modified_smooth_l1(location_pred, flaten_loc_targets, sigma=1.)

    #loc_loss = modified_smooth_l1(location_pred, tf.stop_gradient(gtargets))
    loc_loss = tf.reduce_mean(tf.reduce_sum(loc_loss, axis=-1), name='location_loss') # <-------(2) loc_loss : location_pred vs flatten_loc_targets
    tf.summary.scalar('location_loss', loc_loss)
    tf.losses.add_loss(loc_loss)

    l2_loss_vars = []
    for trainable_var in tf.trainable_variables():
        if '_bn' not in trainable_var.name:
            if 'conv4_3_scale' not in trainable_var.name:
                l2_loss_vars.append(tf.nn.l2_loss(trainable_var)) #<---------(3) l2_loss_vars
            else:
                l2_loss_vars.append(tf.nn.l2_loss(trainable_var) * 0.1)

    # Add weight decay to the loss. We exclude the batch norm variables because
    # doing so leads to a small improvement in accuracy.
    total_loss = tf.add(cross_entropy + loc_loss, tf.multiply(params['weight_decay'], tf.add_n(l2_loss_vars), name='l2_loss'), name='total_loss')
```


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
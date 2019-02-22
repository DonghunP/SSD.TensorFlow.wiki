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
    if mode == tf.estimator.ModeKeys.TRAIN:
        global_step = tf.train.get_or_create_global_step()

        lr_values = [params['learning_rate'] * decay for decay in params['lr_decay_factors']]
        learning_rate = tf.train.piecewise_constant(tf.cast(global_step, tf.int32),
                                                    [int(_) for _ in params['decay_boundaries']],
                                                    lr_values)
        truncated_learning_rate = tf.maximum(learning_rate, tf.constant(params['end_learning_rate'], dtype=learning_rate.dtype), name='learning_rate')
        # Create a tensor named learning_rate for logging purposes.
        tf.summary.scalar('learning_rate', truncated_learning_rate)

        optimizer = tf.train.MomentumOptimizer(learning_rate=truncated_learning_rate,
                                                momentum=params['momentum'])
        optimizer = tf.contrib.estimator.TowerOptimizer(optimizer)

        # Batch norm requires update_ops to be added as a train_op dependency.
        update_ops = tf.get_collection(tf.GraphKeys.UPDATE_OPS)
        with tf.control_dependencies(update_ops):
            train_op = optimizer.minimize(total_loss, global_step)
    else:
        train_op = None

    return tf.estimator.EstimatorSpec(
                              mode=mode,
                              predictions=predictions,
                              loss=total_loss,
                              train_op=train_op,
                              eval_metric_ops=metrics,
                              scaffold=tf.train.Scaffold(init_fn=get_init_fn()))
```


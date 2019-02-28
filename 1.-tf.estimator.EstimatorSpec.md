[tf.estimator.EstimatorSpec](https://www.tensorflow.org/api_docs/python/tf/estimator/EstimatorSpec)  
`model_fn`으로 부터 반환되는 연산과 객체이며 Estimator로 부터 실행되는 모델을 정의하게 된다.


아래 코드 형식대로 모델을 만들고, `mode`에 따라 독립인 loss, train_op, predictions를 정의하고 그것을 `tf.estimator.EstimatorSpec`에서 인자로 거둬들이는(?) 형태로 코드를 구성한다.  

For mode == ModeKeys.TRAIN: required fields are loss and train_op.  
For mode == ModeKeys.EVAL: required field is loss.  
For mode == ModeKeys.PREDICT: required fields are predictions.  

예를 들어 train_op는 평가와 추론시에 필요로 하지 않는다. 따라서 None값이 들어간다. 

```python
def my_model_fn(features, labels, mode):
  if (mode == tf.estimator.ModeKeys.TRAIN or
      mode == tf.estimator.ModeKeys.EVAL):
    loss = ...
  else:
    loss = None
  if mode == tf.estimator.ModeKeys.TRAIN:
    train_op = ...
  else:
    train_op = None
  if mode == tf.estimator.ModeKeys.PREDICT:
    predictions = ...
  else:
    predictions = None

  return tf.estimator.EstimatorSpec(
      mode=mode,
      predictions=predictions,
      loss=loss,
      train_op=train_op)
```
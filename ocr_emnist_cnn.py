import tensorflow_datasets as tfds
import tensorflow as tf
import matplotlib.pyplot as plt

(ds_train, ds_test), ds_info = tfds.load(
    'emnist/letters',
    split=['train', 'test'],
    as_supervised=True,
    with_info=True
)

def prepare(ds):
    return ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))

ds_train = prepare(ds_train)
ds_test = prepare(ds_test)

for img, label in ds_train.take(6):
    plt.imshow(tf.squeeze(img), cmap='gray')
    plt.title(chr(label.numpy() + 64))
    plt.axis('off')
    plt.show()

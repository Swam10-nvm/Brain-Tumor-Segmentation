import os
import random
from glob import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

SEED = 42
IMG_SIZE = (256, 256)
BATCH_SIZE = 8
EPOCHS = 40
DATA_DIR = "data"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

image_paths = sorted(glob(os.path.join(DATA_DIR, "images", "*")))
mask_paths = sorted(glob(os.path.join(DATA_DIR, "masks", "*")))

def map_images_masks(images, masks):
    mask_map = {os.path.basename(p): p for p in masks}
    paired = []
    for p in images:
        name = os.path.basename(p)
        if name in mask_map:
            paired.append((p, mask_map[name]))
    return paired

paired = map_images_masks(image_paths, mask_paths)
random.shuffle(paired)
n = len(paired)
train_split = int(0.75 * n)
val_split = int(0.90 * n)

train_pairs = paired[:train_split]
val_pairs = paired[train_split:val_split]
test_pairs = paired[val_split:]

def make_dataset(pairs, batch_size=BATCH_SIZE, shuffle=True, augment=False):
    img_paths = [p for p, m in pairs]
    mask_paths = [m for p, m in pairs]
    ds = tf.data.Dataset.from_tensor_slices((img_paths, mask_paths))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(pairs), seed=SEED)
    def _parse(img_path, mask_path):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_image(img, channels=1, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0
        mask = tf.io.read_file(mask_path)
        mask = tf.image.decode_image(mask, channels=1, expand_animations=False)
        mask = tf.image.resize(mask, IMG_SIZE, method="nearest")
        mask = tf.cast(mask, tf.float32) / 255.0
        mask = tf.where(mask > 0.5, 1.0, 0.0)
        if augment:
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_left_right(img)
                mask = tf.image.flip_left_right(mask)
            if tf.random.uniform(()) > 0.5:
                img = tf.image.flip_up_down(img)
                mask = tf.image.flip_up_down(mask)
        return img, mask
    ds = ds.map(_parse, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_pairs, augment=True)
val_ds = make_dataset(val_pairs, shuffle=False)
test_ds = make_dataset(test_pairs, shuffle=False)

def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x

def encoder_block(x, filters):
    c = conv_block(x, filters)
    p = layers.MaxPooling2D((2,2))(c)
    return c, p

def decoder_block(x, skip, filters):
    x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    x = layers.Concatenate()([x, skip])
    x = conv_block(x, filters)
    return x

def build_unet(input_shape=(*IMG_SIZE,1), n_filters=16):
    inputs = layers.Input(shape=input_shape)
    c1, p1 = encoder_block(inputs, n_filters)
    c2, p2 = encoder_block(p1, n_filters*2)
    c3, p3 = encoder_block(p2, n_filters*4)
    c4, p4 = encoder_block(p3, n_filters*8)
    bn = conv_block(p4, n_filters*16)
    d4 = decoder_block(bn, c4, n_filters*8)
    d3 = decoder_block(d4, c3, n_filters*4)
    d2 = decoder_block(d3, c2, n_filters*2)
    d1 = decoder_block(d2, c1, n_filters)
    outputs = layers.Conv2D(1, 1, activation="sigmoid")(d1)
    model = models.Model(inputs, outputs)
    return model

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.BinaryCrossentropy()(y_true, y_pred)
    return 0.5 * bce + 0.5 * dice_loss(y_true, y_pred)

model = build_unet()
model.compile(optimizer=Adam(1e-4), loss=bce_dice_loss, metrics=[dice_coef, "binary_accuracy"])

ckpt = ModelCheckpoint("unet_best.h5", monitor="val_dice_coef", mode="max", save_best_only=True)
lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4)
es = EarlyStopping(monitor="val_dice_coef", mode="max", patience=10, restore_best_weights=True)

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[ckpt, lr, es])
results = model.evaluate(test_ds)
print(results)

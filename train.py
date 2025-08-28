import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import os

# dataset paths
train_dir = "dataset/train"
test_dir = "dataset/test"

# parameters
img_size = 224
batch_size = 32
num_classes = len(os.listdir(train_dir))  # counts your folders (mask/no_mask/incorrect)

# data generators (with augmentation for training + validation split)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
    validation_split=0.2   # ✅ 20% of train used for validation
)

# training generator (80% of train/)
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

# validation generator (20% of train/)
val_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)

# load MobileNetV2 base
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(img_size, img_size, 3))
base_model.trainable = False  # freeze base layers

# add custom head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
preds = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=preds)

# compile
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# train
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5
)

# save model
model.save("mask_detector.h5")
print("✅ Model saved as mask_detector.h5")

# test evaluation (final exam)
test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    test_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

loss, acc = model.evaluate(test_gen)
print(f"📊 Final Test Accuracy: {acc:.2%}")

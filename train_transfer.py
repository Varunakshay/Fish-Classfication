# train_transfer.py
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ========== DATA GENERATORS ==========
train_dir = "data/train"

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

# Create TRAIN + VALIDATION flows FIRST
train_flow = train_gen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    subset="training"
)

val_flow = train_gen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    subset="validation"
)

num_classes = train_flow.num_classes

# ========== MODEL ==========
base = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base.trainable = False

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs=base.input, outputs=outputs)
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ========== CHECKPOINT ==========
checkpoint = ModelCheckpoint(
    "best_mobilenet.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ========== TRAIN TOP LAYERS ==========
history = model.fit(
    train_flow,
    epochs=8,
    validation_data=val_flow,
    callbacks=[checkpoint]
)

# ========== FINE TUNE ==========
base.trainable = True

for layer in base.layers[:100]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

checkpoint2 = ModelCheckpoint(
    "best_mobilenet_finetuned.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

history2 = model.fit(
    train_flow,
    epochs=5,
    validation_data=val_flow,
    callbacks=[checkpoint2]
)

# ========== SAVE CLASS LABELS ==========
with open("class_indices.json", "w") as f:
    json.dump(train_flow.class_indices, f)

print("Training complete!")
print("Saved: best_mobilenet.h5, best_mobilenet_finetuned.h5, class_indices.json")

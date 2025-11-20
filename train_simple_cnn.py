import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint

# reuse the train_flow and val_flow from data_prep (or re-create them here)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen = ImageDataGenerator(rescale=1./255, rotation_range=20,
                               width_shift_range=0.1, height_shift_range=0.1,
                               zoom_range=0.1, horizontal_flip=True, validation_split=0.2)

train_flow = train_gen.flow_from_directory("data/train", target_size=(224,224), batch_size=32, subset='training')
val_flow = train_gen.flow_from_directory("data/train", target_size=(224,224), batch_size=32, subset='validation')

num_classes = train_flow.num_classes

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

checkpoint = ModelCheckpoint('best_simple_cnn.h5', monitor='val_accuracy', save_best_only=True)

model.fit(train_flow, epochs=10, validation_data=val_flow, callbacks=[checkpoint])

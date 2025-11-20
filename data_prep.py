from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_flow = train_gen.flow_from_directory(
    "data/train",
    target_size=(224,224),
    batch_size=32,
    subset='training'
)

val_flow = train_gen.flow_from_directory(
    "data/train",
    target_size=(224,224),
    batch_size=32,
    subset='validation'
)

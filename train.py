import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset Path
train_path = r"C:\Users\Poonam Jaiswal\Desktop\Crop_Disease_Prediction\dataset\New Plant Diseases Dataset(Augmented)\train"

valid_path = r"C:\Users\Poonam Jaiswal\Desktop\Crop_Disease_Prediction\dataset\New Plant Diseases Dataset(Augmented)\valid"
train_datagen = ImageDataGenerator(
    rescale=1./255
)

valid_datagen = ImageDataGenerator(
    rescale=1./255
)
train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(128,128),
    batch_size=8,
    class_mode="categorical"
)

valid_generator = valid_datagen.flow_from_directory(
    valid_path,
    target_size=(128,128),
    batch_size=8,
    class_mode="categorical"
)
print("Dataset Loaded Successfully")
print("Training Classes :", train_generator.num_classes)
print("Training Images :", train_generator.samples)
print("Validation Images :", valid_generator.samples)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
model = Sequential()

# First Convolution Layer
model.add(Conv2D(
    32,
    (3,3),
    activation='relu',
    input_shape=(128,128,3)
))

model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(
    64,
    (3,3),
    activation='relu'
))

model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(
    128,
    (3,3),
    activation='relu'
))

model.add(MaxPooling2D(pool_size=(2,2)))
# Flatten Layer
model.add(Flatten())

# Fully Connected Layer
model.add(Dense(512, activation='relu'))

# Dropout Layer
model.add(Dropout(0.5))

# Output Layer
model.add(Dense(train_generator.num_classes, activation='softmax'))
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
# Model Summary
model.summary()
history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=4
)
model.save("model/plant_disease_model.keras")

print("Model Saved Successfully!")

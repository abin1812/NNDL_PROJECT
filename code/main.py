# %% [markdown]
# # Bone Fracture Detection

# %% [markdown]
# #### Import the required libraries

# %%
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from sklearn.utils import class_weight
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import load_img, img_to_array
import zipfile
import warnings
warnings.filterwarnings('ignore')


# %%
zip_ref = zipfile.ZipFile('/content/bone-fracture-detection-using-xrays.zip', 'r')
zip_ref.extractall('/content')
zip_ref.close()

# %% [markdown]
# #### Preprocess the data

# %%
train_path = r"E:\Apache24\htdocs\OrthoVision\archive\BoneFractureYolo8\train"
test_path  = r"E:\Apache24\htdocs\OrthoVision\archive\BoneFractureYolo8\valid"
# %%
train_datagen = image.ImageDataGenerator(
    rotation_range=15,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_datagen= image.ImageDataGenerator(
    rotation_range=15,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    width_shift_range=0.1,
    height_shift_range=0.1
)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size = (224,224),
    batch_size = 4,
    class_mode = 'binary')

validation_generator = val_datagen.flow_from_directory(
    test_path,
    target_size = (224,224),
    batch_size = 4,
    shuffle=True,
    class_mode = 'binary')

# %% [markdown]
# #### Model building using pre-trained EfficientNetB3

# %%
base_model = tf.keras.applications.EfficientNetB3(weights='imagenet', input_shape=(224, 224, 3), include_top=False)

for layer in base_model.layers:
    layer.trainable = False

input_layer = layers.Input(shape=(224, 224, 3))
x = base_model(input_layer)
x = layers.GaussianNoise(0.25)(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(512, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.GaussianNoise(0.25)(x)
x = layers.Dropout(0.25)(x)

output_layer = layers.Dense(1, activation='sigmoid')(x)

model = models.Model(inputs=input_layer, outputs=output_layer)

model.summary()

# %%
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy','Precision','Recall','AUC'])

# %% [markdown]
# #### Model Training

# %%
lrp=ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=2)
filepath='best_model.keras'
checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
call=[checkpoint,lrp]
history = model.fit(
    train_generator,
    epochs = 10,
    validation_data=validation_generator,
    batch_size = 50,
    callbacks=call
    )

# %% [markdown]
# #### Evaluation

# %%
validation_generator.reset()
predictions = model.predict(validation_generator)
predicted_classes = (predictions > 0.5).astype(int).flatten()
true_classes = validation_generator.classes
class_labels = list(validation_generator.class_indices.keys())
accuracy = accuracy_score(true_classes, predicted_classes)
print(f'The accuracy of the model is: {accuracy:.4f}')
print(classification_report(true_classes, predicted_classes, target_names=class_labels))

# %% [markdown]
# #### Visualizing accuracy and loss over epochs

# %%
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

# %%
plt.plot(epochs_range, acc, label='Training Accuracy', color='red')
plt.plot(epochs_range, val_acc, label='Validation Accuracy', color='blue')
plt.legend(loc=0)
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()

# %%
plt.plot(epochs_range, loss, label='Training Loss', color='red')
plt.plot(epochs_range, val_loss, label='Validation Loss', color='blue')
plt.legend(loc=0)
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.show()

# %% [markdown]
# #### Model Prediction

# %%
def predict_bone_fracture(image_path, model):
    img = load_img(image_path, target_size=(224, 224))
    imag = img_to_array(img) 
    imaga = np.expand_dims(imag, axis=0)  
    
    ypred = model.predict(imaga)
    confidence = ypred[0][0]

    if confidence < 0.5:
        label = "Fracture"
        confidence_score = (1 - confidence) * 100
    else:
        label = "Normal"
        confidence_score = confidence * 100

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"Prediction: {label}\nConfidence: {confidence_score:.2f}%", fontsize=14, color='blue')
    plt.show()

# %%
image_path = r"E:\Apache24\htdocs\OrthoVision\archive\BoneFractureYolo8\train\images\distal-humeral-fractures-2-_JPEG.rf.39ba3f53047ecb4064613850a1c76fc1.jpg"
predict_bone_fracture(image_path, model)


# %%
image_path = r"E:\Apache24\htdocs\OrthoVision\archive\BoneFractureYolo8\train\images\elbow-dislocation-with-coronoid-process-fracture_jpg.rf.75b67d2e40fe637ba2838e1283f970c5.jpg"
predict_bone_fracture(image_path, model)


import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import json
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

TRAIN_DIR = r'C:\Users\HP\Desktop\industrial_project\Dataset\fire_smoke\img_data\train'
TEST_DIR  = r'C:\Users\HP\Desktop\industrial_project\Dataset\fire_smoke\img_data\test'
IMG_SIZE    = 224
NUM_CLASSES = 3
TRAIN_BATCH = 32

def create_model():
    base = ResNet50(include_top=False, pooling='avg', weights='imagenet')
    model = Sequential([
        base,
        Dense(NUM_CLASSES, activation='softmax') 
    ])
    model.layers[0].trainable = False
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

print("Loading dataset...")
gen = ImageDataGenerator(preprocessing_function=preprocess_input)
train_gen = gen.flow_from_directory(TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=TRAIN_BATCH, class_mode='categorical')
test_gen = gen.flow_from_directory(TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE), batch_size=1, shuffle=False, class_mode='categorical')

label_dict = dict((v, k) for k, v in train_gen.class_indices.items())
with open(r'C:\Users\HP\Desktop\industrial_project\label_dict.json', 'w') as f:
    json.dump(label_dict, f)

print("\nTraining model...")
model = create_model()
model.fit(train_gen, epochs=10, validation_data=test_gen)

model.save(r'C:\Users\HP\Desktop\industrial_project\fire_smoke_model.h5')
print("\nModel saved!")
import opennetwork as onn

onn.init()

onn.setmodel()

model = onn.getmodel("path/to/your/model.json")

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
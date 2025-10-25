import opennetwork as onn

onn.init() # ig we can have the option for tensorflow or keras initiation, but this is good stuff(.)
onn.setmodel()  # playground will open 
# Build from file (requires TensorFlow)
model = onn.getmodel("C:\\Users\\anomi\\Downloads\\neural-network.json")
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()


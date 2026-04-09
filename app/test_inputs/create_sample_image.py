from PIL import Image, ImageDraw
import os
os.makedirs(os.path.dirname(__file__), exist_ok=True)
img = Image.new('L', (224,224), color=128)
d = ImageDraw.Draw(img)
d.rectangle([56,56,168,168], outline=200, width=4)
img.save(os.path.join(os.path.dirname(__file__), 'JPCLN001_test.jpg'))
print('Created', os.path.join(os.path.dirname(__file__), 'JPCLN001_test.jpg'))

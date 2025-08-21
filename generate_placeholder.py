from PIL import Image, ImageDraw, ImageFont
import os

# Create directories if they don't exist
os.makedirs('static', exist_ok=True)

# Create a blank image (light gray background)
img = Image.new('RGB', (200, 300), color='#f0f0f0')
draw = ImageDraw.Draw(img)

# Add text
try:
    font = ImageFont.truetype("arial.ttf", 24)
except:
    font = ImageFont.load_default()

text = "No Cover\nAvailable"
# Modern method to get text size
text_bbox = draw.textbbox((0, 0), text, font=font)
text_width = text_bbox[2] - text_bbox[0]
text_height = text_bbox[3] - text_bbox[1]

# Center the text
x = (200 - text_width) / 2
y = (300 - text_height) / 2
draw.text((x, y), text, fill="black", font=font)

# Save to static folder
img.save('static/placeholder.jpg')
print("Successfully generated placeholder.jpg in static/ folder")
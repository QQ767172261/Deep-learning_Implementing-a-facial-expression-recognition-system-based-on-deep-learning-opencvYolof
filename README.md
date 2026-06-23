基于深度学习的面部表情识别系统(code +model +read)
@[toc]
opencv+Yolo+flask![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2a60a262636142e08fd546fbce6006b5.png)


采用双模型协助，opencv人脸识别模型+Yolo模型

实现基于深度学习的面部表情识别系统，结合OpenCV、YOLO和Flask，可以分为以下几个步骤：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/348f958cb828438b8d267279e24ea1ea.png)


1. **环境搭建**
2. **数据预处理**
3. **模型训练**
4. **模型集成**
5. **Web应用开发**

### 1. 环境搭建

## 代码及文章仅供参考

确保安装了必要的库：

```bash
pip install opencv-python-headless
pip install torch torchvision
pip install flask
```

### 2. 数据预处理

假设你已经有了一个面部表情数据集，例如FER2013。

### 3. 模型训练

#### YOLO模型

YOLO模型用于检测人脸。你可以使用预训练的YOLO模型或自己训练一个。

#### 表情识别模型

这里我们使用一个简单的卷积神经网络（CNN）进行表情识别。

```python
import torch
import torch.nn as nn

class ExpressionModel(nn.Module):
    def __init__(self):
        super(ExpressionModel, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 7)  # 7 classes: Neutral, Happy, Sad, Fear, Anger, Disgust, Surprise
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x
```

### 4. 模型集成

使用OpenCV进行图像处理，并结合YOLO和表情识别模型。

```python
import cv2
import torch
from PIL import Image
import numpy as np

# Load YOLO model
net = cv2.dnn.readNetFromDarknet('yolov3.cfg', 'yolov3.weights')

# Load expression recognition model
expression_model = ExpressionModel()
expression_model.load_state_dict(torch.load('expression_model.pth'))
expression_model.eval()

def detect_faces(image_path):
    image = cv2.imread(image_path)
    blob = cv2.dnn.blobFromImage(image, 1/255, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(net.getUnconnectedOutLayersNames())
    
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                center_x = int(detection[0] * image.shape[1])
                center_y = int(detection[1] * image.shape[0])
                w = int(detection[2] * image.shape[1])
                h = int(detection[3] * image.shape[0])
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                class_ids.append(class_id)
                confidences.append(float(confidence))
                boxes.append([x, y, w, h])
    
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    faces = []
    for i in indices:
        i = i[0]
        box = boxes[i]
        x, y, w, h = box
        face = image[y:y+h, x:x+w]
        faces.append(face)
    return faces

def recognize_expression(face):
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (48, 48))
    face = face.astype(np.float32) / 255.0
    face = np.expand_dims(face, axis=0)
    face = np.expand_dims(face, axis=0)
    with torch.no_grad():
        output = expression_model(torch.tensor(face).float())
        _, predicted = torch.max(output.data, 1)
        return predicted.item()

def process_image(image_path):
    faces = detect_faces(image_path)
    expressions = []
    for face in faces:
        expression = recognize_expression(face)
        expressions.append(expression)
    return expressions
```

### 5. Web应用开发

使用Flask构建一个简单的Web应用。

```python
from flask import Flask, request, jsonify
import os

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        filename = 'temp.jpg'
        file.save(filename)
        expressions = process_image(filename)
        os.remove(filename)
        return jsonify({'expressions': expressions})

if __name__ == '__main__':
    app.run(debug=True)
```

### 运行Web应用

```bash
python app.py
```

访问 `http://127.0.0.1:5000/predict` 并上传一张图片，即可得到表情识别结果。

## 实现一个管理面板![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a6fcd144f4bd4bcd875efa4db7961df8.png)


，展示不同表情的占比情况，并使用柱状图来可视化这些数据，可以使用Python的Flask框架结合前端库如Chart.js或Plotly。以下是一个完整的示例，包括后端和前端代码。

### 后端：Flask

1. **安装依赖**：
   ```bash
   pip install flask pandas matplotlib plotly dash
   ```

2. **创建Flask应用**：

   ```python
   from flask import Flask, render_template, request
   import pandas as pd
   import plotly.graph_objs as go
   import plotly.offline as pyo

   app = Flask(__name__)

   # 示例数据
   emotions = ['Neutral', 'Sad', 'Happy', 'Fear', 'Anger', 'Disgust', 'Surprise']
   counts = [400, 50, 300, 100, 75, 25, 150]
   data = {'Emotion': emotions, 'Count': counts}
   df = pd.DataFrame(data)

   @app.route('/')
   def index():
       return render_template('index.html')

   @app.route('/data')
   def get_data():
       return df.to_json(orient='records')

   if __name__ == '__main__':
       app.run(debug=True)
   ```

### 前端：HTML和JavaScript

1. **创建`templates/index.html`文件**：

   ```html
   <!DOCTYPE html>
   <html lang="en">
   <head>
       <meta charset="UTF-8">
       <meta name="viewport" content="width=device-width, initial-scale=1.0">
       <title>表情识别报告</title>
       <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
   </head>
   <body>
       <div class="container">
           <h1>表情柱状图</h1>
           <p>此图表展示了不同表情的占比情况。通过此图，可以看到用户在最近一次的识别中表现出了哪些表情。</p>
           <div id="chart"></div>
       </div>

       <script>
           fetch('/data')
               .then(response => response.json())
               .then(data => {
                   const emotions = data.map(item => item.Emotion);
                   const counts = data.map(item => item.Count);

                   Plotly.newPlot('chart', [{
                       x: emotions,
                       y: counts,
                       type: 'bar'
                   }], {
                       title: '面部表情报告',
                       xaxis: { title: '表情' },
                       yaxis: { title: '数量' }
                   });
               });
       </script>
   </body>
   </html>
   ```

### 运行应用

1. **运行Flask应用**：
   ```bash
   python app.py
   ```

2. **访问应用**：
   打开浏览器并访问 `http://127.0.0.1:5000`。

### 解释

1. **后端**：
   - 使用Flask框架创建一个简单的Web应用。
   - 定义一个路由 `/data` 来返回表情数据。
   - 使用Pandas处理数据并将其转换为JSON格式。

2. **前端**：
   - 使用HTML和JavaScript创建一个页面。
   - 使用Fetch API从服务器获取数据。
   - 使用Plotly库绘制柱状图。

### 结果

当你访问 `http://127.0.0.1:5000` 时，你会看到一个包含柱状图的页面，显示不同表情的数量分布。

### 扩展功能

- **动态更新**：可以通过WebSocket或其他技术实现实时更新图表。
- **用户交互**：添加更多的交互元素，如筛选器、下拉菜单等。
- **样式定制**：使用CSS和Bootstrap等库来美化界面。

这个示例提供了一个基础的框架，可以根据具体需求进行扩展和优化。

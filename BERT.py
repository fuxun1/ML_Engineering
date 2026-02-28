#使用 Hugging Face transformers 库进行文本分类微调
#核心是加载预训练 BERT 模型并适配到二分类任务
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

# 1. 加载预训练分词器
#分词器是连接自然语言和模型的桥梁，将自然语言转化为模型能看懂的数字张量
#预训练分词器和模型是配套使用的两个核心组件，缺一不可
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

# 2. 对输入句子进行编码
inputs = tokenizer(
    sentences,
    padding="max_length",  # 填充到最大长度
    truncation=True,       # 超过最大长度则截断
    return_tensors="pt"    # 返回 PyTorch 张量
)

# 3. 加载预训练模型并适配到二分类任务
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-cased",
    num_labels=2  # 分类类别数，这里是二分类
)

# 4. 后续：像训练普通 PyTorch 模型一样训练这个模型
# Train model on inputs as a normal training job
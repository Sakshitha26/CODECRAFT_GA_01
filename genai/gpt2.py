from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import load_dataset

# Load model and tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))

# Load dataset
dataset = load_dataset('text', data_files={'train': 'data.txt'})

# Tokenize
def tokenize(example):
    tokens = tokenizer(example['text'], truncation=True, padding='max_length')
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

# ✅ THIS LINE WAS MISSING
tokenized_data = dataset.map(tokenize, batched=True)

# Training setup
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=2,
    per_device_train_batch_size=1
)

# Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data['train']
)

trainer.train()

# Generate text
input_text = "Artificial Intelligence"
input_ids = tokenizer.encode(input_text, return_tensors='pt')

output = model.generate(input_ids, max_length=50)

print(tokenizer.decode(output[0]))
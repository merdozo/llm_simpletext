
data = [
    {
        "complex_text": "İşbu sözleşmenin feshi, taraflardan birinin diğerine yazılı bildirimde bulunmaksızın tek taraflı olarak gerçekleştirilemez ve fesih ihbar süresine riayet edilmesi mecburidir.",
        "simple_summary": "Bu anlaşmayı sonlandırmak isterseniz, diğer tarafa mutlaka yazılı bilgi vermek zorundasınız. Ayrıca, sözleşmede belirtilen önceden bildirme süresine uymak mecburidir."
    },
    {
        "complex_text": "Mücbir sebepler, tarafların kontrolü dışındaki olağanüstü olaylar olup, bu olayların gerçekleşmesi durumunda sözleşme hükümleri askıya alınacaktır.",
        "simple_summary": "Deprem, savaş gibi beklenmedik ve kontrol edilemeyen olaylar olursa, anlaşmadaki kurallar geçici olarak durdurulur."
    },
    # Gerçek bir eğitimde buraya yüzlerce benzer örnek eklenir.
]



import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1. Veri setimizi oluşturduk
data = [
    {
        "complex_text": "İşbu sözleşmenin feshi, taraflardan birinin diğerine yazılı bildirimde bulunmaksızın tek taraflı olarak gerçekleştirilemez ve fesih ihbar süresine riayet edilmesi mecburidir.",
        "simple_summary": "Bu anlaşmayı sonlandırmak isterseniz, diğer tarafa mutlaka yazılı bilgi vermek zorundasınız. Ayrıca, sözleşmede belirtilen önceden bildirme süresine uymak mecburidir."
    },
    {
        "complex_text": "Mücbir sebepler, tarafların kontrolü dışındaki olağanüstü olaylar olup, bu olayların gerçekleşmesi durumunda sözleşme hükümleri askıya alınacaktır.",
        "simple_summary": "Deprem, savaş gibi beklenmedik ve kontrol edilemeyen olaylar olursa, anlaşmadaki kurallar geçici olarak durdurulur."
    },
]

# 2. Hugging Face Dataset formatına dönüştür
dataset = Dataset.from_list(data)

# 3. Temel Modeli ve Tokenizer'ı Tanımlama (Mistral 7B)
model_id = "mistralai/Mistral-7B-v0.1" 
# Alternatif: "meta-llama/Llama-2-7b-hf" (Hesabınızın olması gerekir)

# M1 Mac'inizin CPU ve metal (GPU) özelliklerinden yararlanmak için 'device_map' kullanıyoruz.
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token # Eksik tokenleri tanımla

# Modeli yükle (Quantization ile bellek tasarrufu yapacağız)
# 4-bit quantization (bitsandbytes) M1 için direkt çalışmayabilir, şimdilik tam yükleyelim ve LORA ile optimize edelim.
# model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype=torch.float16)

# Not: M1/M2 Mac'lerde 'mps' (Metal Performance Shaders) kullanmak en verimli yoldur.
model = AutoModelForCausalLM.from_pretrained(model_id)


# 4. Veriyi Token'lara Dönüştürme Fonksiyonu
def tokenize_function(examples):
    # LLM'lere eğitimi bir 'prompt' (istem) formatında veririz:
    # "Giriş: [karmaşık metin] -> Çıkış: [basit özet]"
    prompt = f"Hukuki metni basitleştir:\n\n### GİRİŞ:\n{examples['complex_text']}\n\n### ÇIKIŞ:\n{examples['simple_summary']}"
    
    # Maksimum uzunluğu kısaltarak bellekte yer açıyoruz.
    return tokenizer(prompt, truncation=True, padding="max_length", max_length=256) 

# Veri setini uygula
tokenized_dataset = dataset.map(tokenize_function, batched=True)





# LoRA (Low-Rank Adaptation) ayarları
# R: Ayarlanabilir matrislerin boyutu (ne kadar büyükse o kadar iyi öğrenme, o kadar fazla bellek)
lora_config = LoraConfig(
    r=16, 
    lora_alpha=32, 
    target_modules=["q_proj", "v_proj"], # Hangi katmanları eğiteceğimiz
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Modeli LoRA'ya hazırla
model.add_adapter(lora_config)

# Eğitim Parametreleri
training_args = TrainingArguments(
    output_dir="./fine_tuned_model",
    num_train_epochs=3, # Kaç kez eğitim döngüsü yapılacağı
    per_device_train_batch_size=1, # M1 için 1 idealdir (daha fazlası bellek hatası verebilir)
    gradient_accumulation_steps=4, # Düşük batch size'ı telafi etmek için gradientleri biriktirir
    learning_rate=2e-4,
    fp16=True, # M1 Mac'te hız için yarı hassasiyetli hesaplama kullan
    logging_steps=10,
    save_strategy="epoch",
)

# Eğitici nesnesini oluştur
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# Eğitime Başla!
print("Eğitim Başlıyor...")
trainer.train()

# Eğitilmiş modeli kaydet
trainer.save_model("hukuk_asistani_model")

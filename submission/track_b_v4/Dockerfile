FROM isu-challenge-base

# Encoder ağırlıkları build sırasında, sabit commit ile base imajın HF önbelleğine (HF_HOME=/opt/huggingface) iner.
# Değerlendirme ağsız çalıştığı için çalışma anında yalnız bu önbellek kullanılır.
RUN hf download facebook/dinov2-small --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
 && chmod -R a+rX /opt/huggingface

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# system.py ve weights/ gönderim klasöründen /submission'a salt-okunur bağlanır; COPY gerekmez.

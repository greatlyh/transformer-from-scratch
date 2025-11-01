import math
import torch
import torch.nn as nn
import torch.nn.functional as F
#-----------------------
#Positional Encoding 
# 将位置信息加到词向量中，使模型能够感知序列中的顺序
#-----------------------
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (registered as buffer)."""
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, T, d_model)
        return x + self.pe[:, :x.size(1), :].to(x.device)


# -----------------------
# Scaled Dot-Product Attention (used inside MultiHead)
# -----------------------
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q: (B, heads, T_q, d_k)
    k: (B, heads, T_k, d_k)
    v: (B, heads, T_k, d_v)  (d_v usually == d_k)
    mask: (B, 1, T_q, T_k) or (B, 1, 1, T_k) boolean where 0 means masked out.
    returns:
      out: (B, heads, T_q, d_v)
      attn: (B, heads, T_q, T_k) attention weights (optional)
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # (B, heads, T_q, T_k)
    if mask is not None:
        # mask==0 -> masked; set to large negative so softmax -> 0
        scores = scores.masked_fill(mask == 0, float('-1e9'))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)  # (B, heads, T_q, d_v)
    return out, attn

    
class MultiHeadAttention(nn.Module):
    def __init__(self,d_model,num_heads,dropout=0.1):
        super().__init__()
        assert d_model % num_heads==0, "d_model must be divisible by num_heads"
        self.d_model=d_model
        self.num_heads=num_heads
        self.d_k=d_model//num_heads

        # Linear projections for q, k, v
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # Final output projection
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,q,k,v,mask=None):
        B=q.size(0)
        # Linear projections and split heads
        q_proj = self.w_q(q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        k_proj = self.w_k(k).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        v_proj = self.w_v(v).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        attn_out, attn = scaled_dot_product_attention(q_proj, k_proj, v_proj, mask=mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_k)
        out = self.w_o(attn_out)  # (B, T_q, d_model)
        return self.dropout(out), attn
    
class PositionwiseFFN(nn.Module):
    def __init__(self, d_model,d_ff,dropout=0.1):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(d_model,d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff,d_model),
            nn.Dropout(dropout)
        )
    def forward(self,x):
        return self.net(x)
    
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, src_mask=None):
        # Self-attention (Q=K=V=x)
        attn_out, attn = self.self_attn(x, x, x, mask=src_mask)
        
        # Add & Norm: Attention output + Input -> LayerNorm
        x = x + attn_out
        x = self.ln1(x)

        # Feed-forward network
        ffn_out = self.ffn(x)

        # Add & Norm: Feed-forward output + Input -> LayerNorm
        x = x + ffn_out
        x = self.ln2(x)

        return x, attn

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.enc_dec_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        # x: (B, T_tgt, d_model)  -- decoder input embeddings
        # memory: (B, T_src, d_model) -- encoder outputs
        # 1) masked self-attention (causal)
        self_attn_out, self_attn = self.self_attn(x, x, x, mask=tgt_mask)
        x = x + self_attn_out
        x = self.ln1(x)

        # 2) encoder-decoder attention (query from decoder, key/value from encoder)
        enc_attn_out, enc_attn = self.enc_dec_attn(x, memory, memory, mask=memory_mask)
        x = x + enc_attn_out
        x = self.ln2(x)

        # 3) feed-forward
        ffn_out = self.ffn(x)
        x = x + ffn_out
        x = self.ln3(x)

        return x, self_attn, enc_attn


# -----------------------
# Stacked Encoder / Decoder
# -----------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src_ids, src_mask=None):
        # src_ids: (B, T_src)
        x = self.tok_emb(src_ids)              # (B, T_src, d_model)
        x = self.pos_emb(x)                    # add positional enc
        attentions = []
        for layer in self.layers:
            x, attn = layer(x, src_mask)
            attentions.append(attn)            # attn: (B,heads,T_src,T_src)
        x = self.norm(x)
        return x, attentions                    # x: (B, T_src, d_model)


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=512, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)

    def forward(self, tgt_ids, memory, tgt_mask=None, memory_mask=None):
        # tgt_ids: (B, T_tgt)
        x = self.tok_emb(tgt_ids)              # (B, T_tgt, d_model)
        x = self.pos_emb(x)
        self_attns = []
        enc_dec_attns = []
        for layer in self.layers:
            x, self_attn, enc_attn = layer(x, memory, tgt_mask, memory_mask)
            self_attns.append(self_attn)
            enc_dec_attns.append(enc_attn)
        x = self.norm(x)
        logits = self.output_projection(x)     # (B, T_tgt, vocab_size)
        return logits, self_attns, enc_dec_attns


# -----------------------
# Full Seq2Seq wrapper
# -----------------------
class TransformerSeq2Seq(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_layers=2, num_heads=4, d_ff=512, max_len=512, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        self.decoder = Decoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_len, dropout)

    def forward(self, src_ids, tgt_ids, src_mask=None, tgt_mask=None, memory_mask=None):
        """
        src_ids: (B, T_src)
        tgt_ids: (B, T_tgt)  -- decoder input tokens (teacher forcing: usually shifted right)
        returns:
          logits: (B, T_tgt, vocab_size)
        """
        memory, enc_attns = self.encoder(src_ids, src_mask)
        logits, self_attns, enc_dec_attns = self.decoder(tgt_ids, memory, tgt_mask, memory_mask)
        return logits, (enc_attns, self_attns, enc_dec_attns)

import torch
import torch.nn as nn


#Batch_size, head_size, value_size = n_embd
class Head(nn.Module):
    
    def __init__(self, n_embd ,head_size):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size)
        self.query = nn.Linear(n_embd, head_size)
        self.value = nn.Linear(n_embd, head_size)

    def forward(self, x):
        B,T,C= x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        #计算注意力权重
        wei = q @ k.transpose(-2, -1)/ (self.head_size ** 0.5)
        m = torch.tril(torch.ones((T, T), dtype=torch.bool))
        wei = wei.masked_fill(m==0, float('-inf'))
        wei = torch.softmax(wei, dim=-1)
        out = wei @ v
        return out
    
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, heads_size, num_heads):#定义多头注意力机制的输入维度、每个头的维度和头的数量
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd, heads_size) for _ in range(num_heads)])#创建多个头

    def forward(self, x):
        out = [h(x) for h in self.heads]#将输入x分别传入每个头，得到每个头的输出
        out = torch.cat(out, dim=-1)#将所有头的输出连接起来
        return out
    


x = torch.randn(2, 3, 4)  # Batch_size=2, T=3, n_embd=4
n_embd = 4
heads_size = 2
num_heads = 2
mha = MultiHeadAttention(n_embd, heads_size, num_heads)
output = mha(x)
print(output.shape)  # 输出的形状应该是 (2, 3, 4) 因为每个头的输出维度是 head_size=2，num_heads=2，所以总输出维度是 2*2=4
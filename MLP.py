import torch as th
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_iris

device = 'cuda' if th.cuda.is_available() else 'cpu'

class MLP(nn.Module):
    def __init__ (self, Fan_in, Fan_out, hidden_size):
        super().__init__()
        self.input_size = Fan_in

        self.embedding = nn.Linear(Fan_in, hidden_size)
        self.hidden = nn.Linear(hidden_size, hidden_size,bias=True)
        self.output = nn.Linear(hidden_size, Fan_out, bias=True)
       
    def forward(self, x, y):
        x = self.embedding(x)
        x = self.hidden(x)
        logits = self.output(x)
        
        probs = self.softmax(logits)

        if y is None:
            return probs
        loss = self.cross(probs, y)
        return probs, loss
    
    def softmax(self, x):
        exp = th.exp(x-th.max(x))#数值稳定性
        sum = th.sum(exp, dim=-1, keepdim=True)#此处按行求和形成分类
        return exp/sum
    
    def cross(self, probs, y):
        log_probs = th.log(probs + 1e-8) #数值稳定性
        loss = -th.sum(log_probs[range(len(y)), y])/len(y)
        return loss

    def test(self,x,y):
        with th.no_grad():
            probs = self(x,None)
            loss = self.cross(probs,y)
            return loss.item()
        
    def LBN(self,x):
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, keepdim=True, unbiased=False)
        x = (x - mean) / th.sqrt(var + 1e-5)
        return x
    

iris = load_iris()


def split(x,y,ratio):
    x_train_idx = th.randint(low=0, high=len(iris.data), size=(int(len(iris.data)*ratio),))
    x_test_idx = [i for i in range(len(iris.data)) if i not in x_train_idx]
    train_x = x[x_train_idx]
    train_y = y[x_train_idx]
    test_x = x[x_test_idx]
    test_y = y[x_test_idx]
    return train_x, train_y, test_x, test_y

train_x, train_y, test_x, test_y = split(iris.data, iris.target, 0.8)

train = MLP(4, 3, 9)
train.to(device)
optimizer = th.optim.AdamW(train.parameters(), lr=1e-3)

for i in range(5000):

    x_random_idx = th.randint(low=0, high=len(train_x), size=(64,))

    x = th.tensor(train_x[x_random_idx], dtype=th.float32)
    x = x.to(device)

    y = th.tensor(train_y[x_random_idx], dtype=th.long)
    y = y.to(device)

    probs, loss = train(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"Epoch {i+1}, Loss: {loss.item():.5f}")

with th.no_grad():
    x = th.tensor(test_x, dtype=th.float32)
    x = x.to(device)
    y = th.tensor(test_y, dtype=th.long)
    y = y.to(device)
    loss = train.test(x,y)
    print(f"Test Loss: {loss:.5f}")


with th.no_grad():
    k=0
    x = th.tensor(iris.data, dtype=th.float32)
    x = x.to(device)

    y = th.tensor(iris.target, dtype=th.long)
    y = y.to(device)

    M = []

    result = train(x,None)
    for i in range(len(y)):
       M.append(result[i].max(dim=-1)[1])
       if result[i].max(dim=-1)[1] == y[i]:
           k+=1


    print(th.tensor(M).to(device) ==  y)
    print(f"Accuracy: {k/len(y):.5f}")
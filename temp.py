import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

g = torch.Generator().manual_seed(2147483647)


words = open('names.txt', 'r').read().splitlines()

N = torch.zeros((27, 27), dtype=torch.int32)
chars = sorted(list(set(''.join(words))))
strtoint = {s:i+1 for i,s in enumerate(chars)}
strtoint['.'] = 0
inttostr = {i:s for s,i in strtoint.items()}


for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = strtoint[ch1]
        ix2 = strtoint[ch2]
        N[ix1, ix2] += 1

P = (N+1).float() # We add a count of 1 for model smoothening
P = P / P.sum(1, keepdim=True)

for i in range(10):
    out = []
    ix = 0
    while True:
        p = P[ix]

        #xenc = F.one_hot(torch.tensor[ix]), num_classes=27).float()
        #logcounts = xenc @ W
        #counts = logcounts.exp()
        #p = counts / counts.sum(1, keepdims=True)

        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(inttostr[ix])
        if ix == 0:
            break
    print(''.join(out))


xs, ys = [], [] # Inputs and the targets

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = strtoint[ch1]
        ix2 = strtoint[ch2]
        #print(ch1, ch2)
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs) # Instead of lists of integers
ys = torch.tensor(ys) # We use tensors
num = xs.nelement()

W = torch.randn((27,27), generator=g, requires_grad=True) #Fills a tensor with random numbers from a normal distribution as 27 neurons' weights, each neuron receives 27 inputs

#Gradient Descent
for k in range(1350):
    #forward pass
    xenc = F.one_hot(xs, num_classes=27).float()
    logcounts = xenc @ W
    counts = logcounts.exp()
    probs = counts / counts.sum(1, keepdims=True)
    loss = -probs[torch.arange(num), ys].log().mean() + 0.005*(W**2).mean() # Regularization constt works as model smoothening
    #print(loss.item())

    #backward pass
    W.grad = None
    loss.backward()

    #update
    W.data += -50 * W.grad

print("\n", loss.item(), "\n")

for i in range(10):
    out = []
    ix = 0
    while True:
        p = P[ix]

        #xenc = F.one_hot(torch.tensor[ix]), num_classes=27).float()
        #logcounts = xenc @ W
        #counts = logcounts.exp()
        #p = counts / counts.sum(1, keepdims=True)

        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(inttostr[ix])
        if ix == 0:
            break
    print(''.join(out))
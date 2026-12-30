import torch
import matplotlib.pyplot as plt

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

'''
plt.figure(figsize=(16,16))
plt.imshow(N, cmap='Blues')
for i in range(27):
    for j in range(27):
        chstr = inttostr[i] + inttostr[j]
        plt.text(j, i, chstr, ha="center", va="bottom", color="gray")
        plt.text(j, i, N[i, j].item(), ha="center", va="top", color="gray")
plt.axis("off")
plt.savefig("bigram_counts.png", dpi=150)
plt.show()
'''

# To sample from the N array, we need to convert to probabilities as below

P = N.float()
P = P / P.sum(1, keepdim=True)
# Broadcasts and then proceeds with element wise division
# If keepdim=False, 

g = torch.Generator().manual_seed(2147483647)
for i in range(10):
    out = []
    ix = 0
    while True:
        p = P[ix]
        ix = torch. multinomial(p, num_samples=1, replacement=True, generator=g). item()
        out.append(inttostr[ix])
        if ix == 0:
            break
    print(''.join(out))

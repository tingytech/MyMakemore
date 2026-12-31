import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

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

P = (N+1).float() # We add a count of 1 for model smoothening
P = P / P.sum(1, keepdim=True)

# The above broadcasts and then proceeds with element wise division

# If keepdim=False, aligning to the right as broadcasting rules requires,
# results in summing and normalizing over the columns instead of the rows

# Output of the Bigram Language Model:

'''
g = torch.Generator().manual_seed(2147483647)
for i in range(10):
    out = []
    ix = 0
    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(inttostr[ix])
        if ix == 0:
            break
    print(''.join(out))

'''

# Effectively, we have created a Bigram Language Model by counting how frequently any pairing occurs and then normalizing to get a probability distribution
# The elements of the array P are the parameters of this model

# Evaluating the quality of this model using Negative Log Likelihood as a Loss function
# Goal is to maximize likelihood of the data wrt model parameters
# This is the same as maximizing the log likelihood (log is monotonic)
# This is the same as minimizing the -ve log likelihood
# Which is the same as minimizing the average -ve log likelihood

'''
log_likelihood = 0.0
n = 0

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = strtoint[ch1]
        ix2 = strtoint[ch2]
        prob = P[ix1, ix2]
        logprob = torch.log(prob)
        log_likelihood += logprob
        n += 1
        print(f"{ch1}{ch2}: {prob:.4f} {logprob:.4f}")
print(f"{log_likelihood=}")
negloglike = -log_likelihood
print(f"{negloglike=}")
print(f"{negloglike/n}")
'''

# So far we have arrived at this model explicitly by counting and normalizing
# We next arrive at the same model using a Neural Network Framework

# Creating the training set of bigrams
xs, ys = [], [] # Inputs and the targets

#for w in words[:1]:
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

# For each index of xs, the corresponding index of ys is the integer label of the character that follows (as per the bigram) the integer label of the character in xs

#print(xs)
#print(ys)

# Constructing the first layer
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27), generator=g, requires_grad=True) #Fills a tensor with random numbers from a normal distribution as 27 neurons' weights, each neuron receives 27 inputs

'''

# Since these integers are labels, we use onehot encoding to input into a neural net

import torch.nn.functional as F
xenc = F.one_hot(xs, num_classes=27).float() # Since input was int64, one_hot automatically returns torch.int64, and it doesn't have a parameter to change the output datatype
#print(xs.shape)
#print(xenc.shape)
#print(xenc.dtype)


#print(xenc @ W) #Matrix multiplication, which returns a matrix of size xs.shape by 27
## Each elt of this product tells us the firing rate of each of the 27 neurons we created on every elt of xs
#print((xenc @ W)[3,13]) # Gives us the firing rate of the 13th neuron looking at the third input
#print(xenc[3])
#print(W[:, 13])
#print((xenc[3] * W[:, 13]).sum()) # Matches the above

# This performs Wx (there is no plus b since we're not adding a bias here, there is no non-linearity like tanh)
# We thus feed our 27 dim inputs into a first layer of a neural net having 27 neurons

# We're just going to leave our neural net to be this single linear layer (as small a neural net as possible)
# The idea is that the output Wx is a prob distribution for the next char in the sequence
# Since probs are between 0 and 1 and they add to 1, we treat Wx as log counts and exponentiate

logcounts = xenc @ W # predicts log counts
counts = logcounts.exp() #Equivalent to the N matrix from earlier
probs = counts / counts.sum(1, keepdims=True) #Probs for the next character
# All the operations (exp, /, etc.) are differentiable, so we can backpropogate
# The counts and probs lines together are what is known as a "softmax operation"

# For each example in xs, we have a row that outputed from a neural net that can be interpreted as probabilities, forming a distribution for the next character
# For the tensor probs[n], we have the list of probabilities that each of the 27 characters follows the character of the integer label n
# As we tune W, we get different probabilites, so the goal is to use gradient based optimization of the loss function (avgnegloglikelihood) to tune W such that the probabilities are good

#Optimization

loss = -probs[torch.arange(num), ys].log().mean()

# Backward Pass
W.grad = None # Sets the gradient to zero
loss.backward()

#print(W.grad) # No longer all zeros, each nonzero elt tells us the influence on the loss

W.data += -0.1 * W.grad
'''

print()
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

print(loss.item())

# Here the loss computed is comparable to the loss from the earlier model which we made by just counting
# For Bigrams, it ends up being easy to directly perform the counts and normalize to come up with the model,
# But for more complicated models, the gradient based approach is much more flexible/scalable, while the table gets progressively complicated
# The next steps of complexifying the neural nets, and of increasing the number of previous characters being fed into the neural net
# only fundamentally changes the the computation of log counts in the forward pass

g = torch.Generator().manual_seed(2147483647)

print()
for i in range(10):
    out = []
    ix = 0
    while True:
        #p = P[ix]

        xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
        logcounts = xenc @ W
        counts = logcounts.exp()
        p = counts / counts.sum(1, keepdims=True)

        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(inttostr[ix])
        if ix == 0:
            break
    print(''.join(out))
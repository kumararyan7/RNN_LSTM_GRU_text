import torch

def train_model(model,trainloader,criterion,optimizer,device,epochs=5):
    model.to(device)

    for epoch in range(epochs):
        running_loss = 0.0
        model.train()
        for texts , labels in trainloader:
            texts, labels = texts.to(device),labels.to(device)

            optimizer.zero_grad()
            outputs = model(texts)
            loss = criterion(outputs,labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch{epoch+1}/{epochs},Loss:{running_loss/len(trainloader):.4f}")

def evaluate_model(model,testloader,device):
    model.to(device)
    model.eval()
    correct,total =0,0
    with torch.no_grad():
        for texts,labels in testloader:
            texts,labels= texts.to(device),labels.to(device)
            outputs = model(texts)
            _,predicted = torch.max(outputs,1)
            total += labels.size(0)
            correct+= (predicted== labels).sum().item()
    acc = 100* correct/total
    print(f"Test Accuracy:{acc:.2f}%")
    return acc

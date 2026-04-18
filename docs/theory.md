# Theory: Federated Learning with Differential Privacy

## What is Federated Learning?

**Problem:** You want to train a machine learning model on data from multiple sources (hospitals, phones, organizations), but the data is sensitive and cannot be centralized.

**Solution:** Federated Learning - train the model where the data lives, only share model updates.

### Traditional Machine Learning
```
Hospital A data  ──┐
Hospital B data  ──┼──> Central Server ──> Train Model
Hospital C data  ──┘

Problem: Privacy violation! Patient data exposed.
```

### Federated Learning
```
Hospital A: Train locally ──> Send model updates ──┐
Hospital B: Train locally ──> Send model updates ──┼──> Server Aggregates
Hospital C: Train locally ──> Send model updates ──┘

Result: Global model trained on all data, but raw data never leaves hospitals.
```

---

## How Federated Averaging (FedAvg) Works

**Algorithm:**

1. **Initialization:**
   - Server creates initial global model with random weights
   - Sends model to all clients

2. **Local Training (at each client):**
   - Receive current global model
   - Train on local data for E epochs
   - Compute updated model weights

3. **Aggregation (at server):**
   - Receive weights from all clients: w₁, w₂, ..., wₙ
   - Compute average: w_global = (w₁ + w₂ + ... + wₙ) / n
   - Update global model with averaged weights

4. **Repeat:**
   - Send updated global model back to clients
   - Continue for R communication rounds

**Pseudocode:**
```
for round = 1 to R:
    for each client k in selected_clients:
        w_k = ClientUpdate(w_global)
    
    w_global = Average(w_1, w_2, ..., w_n)
    
    evaluate(w_global)
```

---

## Why is Privacy Still a Concern?

Even though raw data doesn't leave clients, **model updates can leak information**.

### Attack Example: Membership Inference
An attacker with access to model updates can infer:
- "Was this specific patient's data used in training?"
- If the model is very confident on a particular data point, it was likely in training

### Attack Example: Model Inversion
By analyzing gradients, attackers can sometimes reconstruct training data.

**Conclusion:** We need additional privacy protection beyond just federated learning.

---

## What is Differential Privacy?

**Intuitive Definition:** 
"Whether any individual's data is included in the dataset or not, the outcome (model) looks nearly the same."

**Formal Definition (simplified):**
A mechanism M satisfies ε-differential privacy if for any two datasets D and D' that differ in one record:

```
P(M(D) = output) ≤ e^ε × P(M(D') = output)
```

Where:
- ε (epsilon) is the privacy budget (smaller = more private)
- ε = 0: Perfect privacy (but useless model)
- ε = 1: Good privacy (typical target)
- ε = 10: Weak privacy

---

## How to Add Differential Privacy to Federated Learning

### Step 1: Gradient Clipping
**Problem:** Large gradients from one data point can dominate the average.

**Solution:** Clip all gradients to maximum norm C.

```
if ||gradient|| > C:
    gradient = gradient × (C / ||gradient||)
```

This bounds the sensitivity - how much one person can affect the model.

### Step 2: Add Gaussian Noise
**After clipping, add random noise:**

```
noisy_gradient = clipped_gradient + N(0, σ²)
```

Where σ is calibrated based on:
- Clipping threshold C
- Desired privacy budget ε

### Step 3: Privacy Accounting
Track total privacy loss across all rounds:
- Each training round consumes some privacy budget
- Stop when total ε exceeds threshold

---

## The Privacy-Utility Tradeoff

**More Privacy (more noise) → Lower Accuracy**

Example results:
- No DP: 98.5% accuracy, ε = ∞ (no privacy)
- ε = 5.0: 97.8% accuracy (weak privacy)
- ε = 1.0: 96.2% accuracy (good privacy)
- ε = 0.1: 85.3% accuracy (very strong privacy)

The goal is to find the sweet spot where privacy is strong enough and accuracy is still useful.

---

## Real-World Applications

### Google Gboard
- Trains next-word prediction on millions of phones
- User typing data never leaves device
- Model improves for everyone

### Healthcare
- Train disease diagnosis models across hospitals
- Each hospital keeps patient data private
- All benefit from larger, more diverse training set

### Finance
- Fraud detection across banks
- Banks don't share transaction data
- Better fraud models for everyone

---

## Key Takeaways

1. **Federated Learning** solves the data centralization problem
2. **But model updates can still leak information**
3. **Differential Privacy** adds mathematical privacy guarantees
4. **Tradeoff:** Privacy comes at the cost of some accuracy
5. **Impact:** Enables ML on sensitive data that couldn't be used before

---

## References

1. McMahan et al. "Communication-Efficient Learning of Deep Networks from Decentralized Data" (2017)
2. Abadi et al. "Deep Learning with Differential Privacy" (2016)
3. Dwork & Roth "The Algorithmic Foundations of Differential Privacy" (2014)
4. Kairouz et al. "Advances and Open Problems in Federated Learning" (2021)
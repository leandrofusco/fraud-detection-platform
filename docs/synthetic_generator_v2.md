# Gerador sintético v2 — histórico temporal

O gerador original `generate_transactions()` foi preservado para reprodutibilidade e comparação.

A nova função `generate_transactions_v2()` cria transações ordenadas no tempo e calcula `customer_avg_amount` exclusivamente com transações anteriores do mesmo cliente. Para a primeira transação, utiliza um prior populacional fixo (média teórica da distribuição lognormal configurada), acompanhado de `customer_history_count=0` para explicitar o cold start.

`amount_ratio` é calculado com esse baseline histórico. O gerador não usa quantis do conjunto completo para definir a regra de alto valor: utiliza um limiar sintético fixo de R$ 200. O alvo continua sendo artificial e a calibração de prevalência continua ocorrendo no processo de geração do rótulo.

**Não usar `fraud_probability` como feature.** Ela é metadado da simulação, pois é a probabilidade usada para amostrar `is_fraud`.

Exemplo:

```python
from fraud_detection.data import generate_transactions_v2

df = generate_transactions_v2(
    n_transactions=50_000,
    n_customers=5_000,
    fraud_rate=0.01,
    random_state=42,
)
```

Este gerador é uma melhoria para exercícios de validação temporal, não um simulador financeiro realista validado empiricamente.

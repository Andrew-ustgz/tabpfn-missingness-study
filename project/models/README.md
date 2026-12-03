# Fixed TabPFN Checkpoint

Model weights are not redistributed in this repository. The completed experiments use TabPFN 2.2.1 with the v2 classifier checkpoint `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` from [Prior-Labs/TabPFN-v2-clf](https://huggingface.co/Prior-Labs/TabPFN-v2-clf), subject to the upstream access and license terms. The original model metadata is retained in `../configs/sources/tabpfn_model.json`.

Place an appropriately obtained checkpoint in this directory with the exact filename used by the frozen configuration. Its SHA-256 must be:

```text
cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49
```

The protocol's verification code checks the hash. Substituting a different checkpoint creates a different experiment and will not reproduce these results exactly. Reading the report, CSV data, and saved probabilities does not require the model.

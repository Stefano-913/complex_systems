# Friedkin-Johnsen opinion model

## Overview
**Friedkin_Johnsen** is a simulation project that implements the theory of continuous
opinion models (De Groot, Friedkin-Johnsen) and applies it to a given set of
matrices.

### The models

Given a set of **n** agents (sometimes called "users"), their opinions are represented by a floating number in a [0, 1] interval and each agent's opinion evolves according to the ones of its neighbours.  
Multiple topics can be analyzed simultaneously; so the vector that represents each one of a single user's opinions has **1**x**k** shape, with **k** number of topics kept track of.  
The state of the system (the entirety of all users' opinions) would hence be described by a **n**x**k** matrix.

The relationships between users, instead, are defined by an adjacency **n**x**n** matrix, which is required to be stochastic and have non-negative entries.

Turning to the models at hand:  
in a De Groot model, the evolution of an agent's opinion is simply the weighted averaging of its neighbours';  
while a Friedkin-Johnsen model considers another matrix in the system evolution: a susceptibility diagonal matrix, that determines the tendency of an agent to stick to its original opinion (or "prejudice").

The Friedkin-Johnsen model can degenerate in a De Groot model if its susceptibility matrix's diagonal is comprised exclusively of "1" values and the choice between either models is automatic based on the susceptibility matrix provided.
More details about the models can be found here [docs].

---

## Requirements
Python version supported : 3.12 | 3.13 | 3.14  

The project was tested both on Windows and Linux.  
The full list of requirements for use is in [requirements.txt].

## Installation

The suggested way to install the `Friedkin-Johnsen` package is via `pip`:

```bash
  git clone https://github.com/Stefano-913/friedkin_johnsen.git
  cd friedkin_johnsen
  python -m pip install .
```

For development, it's recommended to use the `--editable` flag alogside the
`dev` requirements instead:

```bash
  pip install -r requirements_dev.txt
  python -m pip install --editable
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first
to discuss what you would like to change.

Please make sure to update tests as appropriate.

## License

[MIT](https://choosealicense.com/licenses/mit/)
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

### The matrices

The matrices can be submitted by the user in either .json or .csv files (more on that [here]), or they can be randomly generated from scratch according to user-defined parameters.  
The main interface for the various settings is a configuration file generated
during the program's launch ([]) that the user can fill out according to their wishes.

The output of the simulation will be provided as raw data in a .json file, to be
analyzed separately, and it consists of the trajectory of agents' opinions during
the simulation provided as a dictionary:

```python
    {step_of_the_simulation: opinion_vector}
```
Given that the project can run multiple simulations in parallel, the output type is a dictionary of dictionaries (first key being the simulation index, second being the simulated step).

```python
{
  simulation_0:  
     {step0_of_simulation0: opinion_vector,
      step1_of_simulation0: opinion_vector},
  
  simulation_1:  
     {step0_of_simulation1: opinion_vector,
      step1_of_simulation1: opinion_vector}
}
```
Below, as a concrete example, the results of two simulations produced in a run: 
in a given run the matrices always share the number of users and of topics (respectively 3 and 2 in this case) and here they were randomly generated, so their results differ significantly.

```python
{
    "0": {
        "0": [
                [ 0.6927028372102317, 0.16771517827715882 ],
                [ 0.51396287725356, 0.2308261320014971 ],
                [ 0.8436330025832579, 0.36580901536056515 ]
             ],
        "20": [
                 [ 0.687796397486623, 0.21474903177796656 ],
                 [ 0.6278102144800843, 0.2544169021742767 ],
                 [ 0.7329652472402154, 0.3011163582484242 ]
              ],
        "28": [
                [ 0.6877964031073315, 0.21474902211149766 ],
                 [ 0.6278102226093688, 0.2544168906882672 ],
                 [ 0.7329652525480417, 0.3011163458770536 ]
              ]
    },
    "1": {
        "0": [
                [ 0.8892418954823958, 0.6042930166293335 ],
                [ 0.6819352324504101, 0.539679670445615 ],
                [ 0.47978860183101724, 0.3295814982197379 ]
             ],
        "20": [
                 [ 0.7352784634170416, 0.5251685579056414 ],
                 [ 0.6665684644693786, 0.5099050969883188 ],
                 [ 0.6073065334222791, 0.44088534404774926 ]
              ],
        "29": [
                 [ 0.7352784697465312, 0.5251685807002762 ],
                 [ 0.666568469131273, 0.5099051138567011 ],
                 [ 0.6073065396002566, 0.44088536610467854 ]
              ]
    }
}
```
It can also be noted that the simulations do not report every single step unless
requested: in this example, for instance, the frequency of sampling ("snapshot_frequency") was set to 20 during the launch of the program.  
Only the start and the end states are always guaranteed to be saved, the
user can otherwise dictate the granularity they desire.

The simulation is considered to have ended when the system reaches its limit solution (or when successive steps bring no further progress more broadly) or after the number of steps defined by the user.
Periodic systems will always run for the number of steps given to them.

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
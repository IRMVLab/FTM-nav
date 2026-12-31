# FTM
This is an official GitHub Repository for paper "Frontier-enhanced Topological Memory with
Improved Exploration Awareness for
Embodied Visual Navigation"

## Setup
### Requirements
The source code is tested in the following setting. 
- Python 3.8
- habitat-sim  
- habitat-lab 
- nerfacc

Please refer to [habitat-sim](https://github.com/facebookresearch/habitat-sim.git) and [habitat-lab](https://github.com/facebookresearch/habitat-lab.git) for installation.


### Habitat Dataset (Gibson, MP3D) Setup



The recommended folder structure of habitat-lab:
```
habitat-lab
    └──habitat
        └── data
            └── datasets
            │   └── pointnav
            │       └── gibson
            │           └── v1
            │               └── train
            │               └── val
            └── scene_datasets
                └── gibson_habitat
                    └── *.glb, *.navmeshs  
```




## Quick start
 
    
    python collect_IL_data.py --ep-per-env 200 --num-procs 4 --split train --data-dir /path/to/save/data
    python train_bc.py --config configs/ftm.yaml --stop --gpu 0 --data-dir /path/to/save/data
    

    


## License
This project is released under the MIT License. See [LICENSE](LICENSE).
#include <iostream>
#include <torch/torch.h>
#include "agente.h"


void agente::init(double t, ...){

    obs_dim = 2, hidden = 64, n_acciones = 3;
    pasos = episodios = 0;

    epsilon = 1.0;
    epsilon_min = 0.05;
    epsilon_decay = 0.999;
    rng.seed(std::random_device{}());

    torch::manual_seed(42);
    device = torch::cuda::is_available() ? torch::Device(torch::kCUDA)
                                        : torch::Device(torch::kCPU);

    policy_net = Net(obs_dim, hidden, n_acciones);

    policy_net -> to(device);

    policy_net -> eval();

    sigma = INF;
    action = 0;
}

int agente::elegir_accion(){
    std::uniform_real_distribution<double> u(0.0, 1.0);
    int a;
    if(u(rng) < epsilon){
        std::uniform_int_distribution<int> d(0, (int)n_acciones - 1);
        a = d(rng);
    } else {
        torch::NoGradGuard ng;
        auto s = torch::tensor(estado).view({1, obs_dim}).to(device);
        a = policy_net -> forward(s).argmax(1).item<int>();
    }
    epsilon = std::max(epsilon_min, epsilon * epsilon_decay);
    return a;
}


Event agente::lambda(double t){
    return Event(&action, 0);
}

double agente::ta(double t) {
	return sigma;
}

void agente::dint(double t) {
	sigma = INF;
}

void agente::dext(Event x, double t) {
    sigma = sigma - e;

    if (x.port == 0){
        // Observacion del entorno: se guarda el estado y se elige una accion
        Observacion *obs = (Observacion *) x.value;
        if(obs -> terminated || obs -> truncated){
            // Estado terminal: no se actua, el entorno se reinicia solo
            episodios ++;
            pasos = 0;
        } else {
            estado = obs -> state;
            action = elegir_accion();
            pasos ++;
            sigma = 0.0; // emite la accion ya
        }

    }else if(x.port == 1){
        // Red actualizada por el optimizador: se copian sus pesos
        Net *red = (Net *) x.value;
        torch::NoGradGuard ng;
        auto src = (*red) -> parameters();
        auto dst = policy_net -> parameters();
        for(size_t i = 0; i < dst.size(); i++){
            dst[i].copy_(src[i]);
        }
        // sigma no se toca: si habia una accion pendiente, se mantiene
    }
}

void agente::exit() {
	// TODO: es para liberar memoria
}

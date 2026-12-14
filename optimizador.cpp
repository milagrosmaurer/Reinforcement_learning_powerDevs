#include <iostream>
#include <torch/torch.h>
#include "optimizador.h"

void optimizador::optimizar(const std::vector<Transition> &batch){
    const int64_t B = batch.size();
    if(B == 0) return;
    std::vector<float> s, s2, r, d;
    std:: vector<int64_t> a;
    s.reserve(B * obs_dim);
    s2.reserve(B*obs_dim);

    for(const auto &tr : batch){
        s.insert(s.end(), tr.state.begin(), tr.state.end());
        s2.insert(s2.end(), tr.next_state.begin(), tr.next_state.end());
        a.push_back(tr.action);
        r.push_back(tr.reward);
        d.push_back(tr.terminated ? 1.f : 0.f);
    }

    auto S = torch::tensor(s).view({B, obs_dim}).to(device);
    auto S2 = torch::tensor(s2).view({B, obs_dim}).to(device);
    auto A = torch::tensor(a).to(device);
    auto R = torch::tensor(r).to(device);
    auto D = torch::tensor(d).to(device);

    policy_net -> train();
    auto q = policy_net -> forward(S).gather(1, A.unsqueeze(1)).squeeze(1);

    torch::Tensor objetivo;
    {
        torch::NoGradGuard no_grad;
        auto q_next = target_net -> forward(S2).amax(1);
        objetivo = R + gamma * q_next * (1 - D);
    }

    auto loss = torch::nn::functional::smooth_l1_loss(q, objetivo);
    opt -> zero_grad();
    loss.backward();
    torch::nn::utils::clip_grad_value_(policy_net->parameters(), 100);
    opt -> step();

    ultima_loss = loss.item<double>();
    actualizaciones ++;
}

void optimizador::actualizar_target(){
    // Copia directa (hard update) de los pesos de policy_net a target_net
    torch::NoGradGuard no_grad;
    auto p = policy_net -> parameters();
    auto q = target_net -> parameters();

    for (size_t i = 0; i < p.size(); i++){
        q[i].copy_(p[i]);
    }
}

void optimizador::init(double t, ...){

    obs_dim = 2, hidden = 64, n_acciones = 3;
    gamma = 0.99, lr = 1e-3;
    N_target = 100;   // cada cuantas actualizaciones se copia policy_net -> target_net
    pasos = episodios = actualizaciones = 0;
    ultima_loss = 0.0;

    torch::manual_seed(42);
    device = torch::cuda::is_available() ? torch::Device(torch::kCUDA)
                                        : torch::Device(torch::kCPU);

    policy_net = Net(obs_dim, hidden, n_acciones);
    target_net = Net(obs_dim, hidden, n_acciones);
    policy_net -> to(device);
    target_net -> to(device);

    actualizar_target();

    target_net -> eval();

    opt = std::make_unique<torch::optim::Adam>(
        policy_net -> parameters(), torch::optim::AdamOptions(lr)
    );
    sigma = INF;
}


Event optimizador::lambda(double t){
    return Event(&policy_net, 0);
}

double optimizador::ta(double t) {
	return sigma;
}

void optimizador::dint(double t) {
	sigma = INF; 
}

void optimizador::dext(Event x, double t) {
    sigma = sigma - e;

    if (x.port == 0){
        // Observacion del entorno: solo se usa para estadisticas
        Observacion *obs = (Observacion *) x.value;
        pasos++;
        if(obs -> terminated || obs -> truncated){
            episodios ++;
        }

    }else if(x.port == 1){
        // por aca viene el batch de transiciones: se actualizan los pesos
        auto *batch = (std::vector<Transition> *) x.value;
        optimizar(*batch);
        if(actualizaciones % N_target == 0){
            actualizar_target(); // hard update cada N_target pasos de optimizacion
        }
        sigma = 0.0;            // emite la red actualizada hacia el agente
    }
}

void optimizador::exit() {
	// TODO: es para liberar memoria
}

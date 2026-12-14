#ifndef AGENTE_H
#define AGENTE_H

#include <iostream>
#include <string>
#include <vector>
#include <tuple>
#include <deque>
#include <random>
#include <memory>
#include <torch/torch.h>
#include <simulator.h>
#include <event.h>
#include "rl_tipos.h"
#include "red.h"


class agente:
    public Simulator {
        // Declare here the state, output
        // variables and parameters
        double sigma;


        // Copia local de la red: se sincroniza con la del optimizador
        torch::Device device{torch::kCPU};
        Net policy_net{nullptr};

        int64_t obs_dim, hidden, n_acciones;

        long pasos, episodios;
        int action;
        std::vector<float> estado;

        // Exploracion epsilon-greedy
        double epsilon, epsilon_min, epsilon_decay;
        std::mt19937 rng;

        int elegir_accion();

        public:

            agente(const char *n): Simulator(n) {};

            void init(double, ...);
            double ta(double t);
            void dint(double);
            void dext(Event , double );
            Event lambda(double);
            void exit();



    };

#endif

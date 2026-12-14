#ifndef OPTIMIZADOR_H
#define OPTIMIZADOR_H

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


class optimizador: 
    public Simulator { 
        // Declare here the state, output
        // variables and parameters
        double sigma;

        
        //Guardar los pesos de la red para pasarselos al agente
        torch::Device device{torch::kCPU};
        Net policy_net{nullptr};
        Net target_net{nullptr};
        std::unique_ptr<torch::optim::Adam> opt;

        int64_t obs_dim, hidden, n_acciones;
        double gamma, lr;
        long N_target; // cada cuantos pasos de optimizacion se copia la red target

        long pasos, episodios, actualizaciones;
        double ultima_loss;

        void optimizar(const std::vector<Transition> &batch);
        void actualizar_target(); // copia directa policy_net -> target_net
        

        public:
            
            optimizador(const char *n): Simulator(n) {};

            void init(double, ...);
            double ta(double t);
            void dint(double);
            void dext(Event , double );
            Event lambda(double);
            void exit();

        
        
    };

#endif
#ifndef REPLAY_BUFFER_H
#define REPLAY_BUFFER_H

#include <iostream>
#include <string>
#include <vector>
#include <tuple>
#include <deque>
#include <random>
#include <simulator.h>
#include <event.h>
#include "rl_tipos.h"


class buffer_rl:
    public Simulator {
        // Declare here the state, output
        // variables and parameters
        double sigma;
        std::vector<Transition> memoria;
        size_t capacidad;
        size_t pos; //proximo indice donde escribir
        size_t tamanio;
        int cant_guardados;
        int M_optimizar;

        Transition transicion_en_espera;
        std::vector<Transition> batch;

        int episodios;
        int pasos;
        size_t batch_size;
        std::mt19937 rng;
        bool tiene_accion;

        public:

            buffer_rl(const char *n): Simulator(n) {};
            void agregar(const Transition &t);
            const Transition &obtener(size_t i) const;
            void muestrear(size_t n);

            void init(double, ...);
            double ta(double t);
            void dint(double);
            void dext(Event , double );
            Event lambda(double);
            void exit();

    };

#endif

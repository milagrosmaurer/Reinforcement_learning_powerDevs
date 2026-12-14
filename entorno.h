#ifndef ENTORNO_H
#define ENTORNO_H

#include <iostream>
#include <string>
#include <vector>
#include <simulator.h>
#include <event.h>
#include "rl_tipos.h"


class entorno:
    public Simulator {
        // Declare here the state, output
        // variables and parameters
        double sigma;

        float pos;
        float vel;
        bool terminated;
        bool truncated;
        float reward;
        Observacion observacion;
        float force;
        float gravity;


        long pasos, episodios;

        void reiniciar();
        void actualizar_observacion();


        public:

            entorno(const char *n): Simulator(n) {};

            void init(double, ...);
            double ta(double t);
            void dint(double);
            void dext(Event , double );
            Event lambda(double);
            void exit();



    };

#endif

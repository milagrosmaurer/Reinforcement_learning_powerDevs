#include <iostream>
#include <algorithm>
#include <cmath>
#include "entorno.h"

// Constantes de Mountain Car (mismas que Gymnasium)
static const float MIN_POS  = -1.2f;
static const float MAX_POS  =  0.6f;
static const float MAX_VEL  =  0.07f;
static const float GOAL_POS =  0.5f;
static const long  MAX_PASOS = 200;


void entorno::actualizar_observacion(){
    observacion.state = {pos, vel};
    observacion.reward = reward;
    observacion.terminated = terminated;
    observacion.truncated = truncated;
}

void entorno::reiniciar(){
    pos = -0.5f;
    vel = 0.0f;
    pasos = 0;
    terminated = false;
    truncated = false;
    actualizar_observacion();
}

void entorno::init(double t, ...){
    episodios = 0;
    reward = -1.0f;
    force = 0.001f;
    gravity = 0.0025f;
    reiniciar();
    sigma = 0.0; // emite la observacion inicial en t = 0
}


Event entorno::lambda(double t){
    return Event(&observacion, 0);
}

double entorno::ta(double t) {
	return sigma;
}

void entorno::dint(double t) {
    if(terminated || truncated){
        // Se acaba de emitir la observacion terminal: se reinicia el
        // episodio y se emite de inmediato el estado inicial del siguiente.
        episodios ++;
        reiniciar();
        sigma = 0.0;
    } else {
        sigma = INF; // espera la proxima accion del agente
    }
}

void entorno::dext(Event x, double t) {
//vel = vel_vie + ((accion - 1) * FORCE + math.cos(3 * pos_vie) * (-GRAVITY))
//pos = pos_vie + vel
    if (x.port == 0){
        pasos ++;

        int accion = *(int *) x.value;
        float vel_vie = vel;
        float pos_vie = pos;

        vel = vel_vie + ((accion - 1)*force + std::cos(3 * pos_vie) * (-gravity));
        vel = std::clamp(vel, -MAX_VEL, MAX_VEL);
        pos = pos_vie + vel;
        pos = std::clamp(pos, MIN_POS, MAX_POS);
        if(pos <= MIN_POS && vel < 0) vel = 0.0f; // choca con la pared izquierda

        terminated = pos >= GOAL_POS;
        truncated = !terminated && pasos >= MAX_PASOS;

        actualizar_observacion();
        sigma = 1.0;
    } else {
        sigma = sigma - e;
    }
}

void entorno::exit() {
	// TODO: es para liberar memoria
}

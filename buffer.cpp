#include "buffer.h"


using namespace std;

void buffer_rl::agregar(const Transition &t){
    memoria[pos] = t;
    pos = (pos + 1)%capacidad;
    if(tamanio < capacidad) tamanio ++;
}

const Transition &buffer_rl::obtener(size_t i) const{
    return memoria[i];
}

void buffer_rl::muestrear(size_t n){
    batch.clear();
    if(tamanio == 0) return; // evita dist(0, -1) -> rango invalido
    std::uniform_int_distribution<size_t> dist(0, tamanio - 1);
    for(size_t k = 0; k < n; k++){
        batch.push_back(memoria[dist(rng)]);
    }
}


void buffer_rl::init(double t, ...) {
    capacidad = 10000;
    M_optimizar = 1;
    batch_size = 64;
    pos = 0;
    tamanio = 0;
    episodios = 0;
    pasos = 0;
    cant_guardados = 0;
    memoria.resize(capacidad);
    rng.seed(std::random_device{}());
    sigma = INF;
    tiene_accion = false;
}



Event buffer_rl::lambda(double t){
    muestrear(batch_size);
    return Event(&batch, 0);
}

double buffer_rl::ta(double t) {
    return sigma;
}

void buffer_rl::dint(double t) {
    sigma = INF; // passivates till next message from the environment
}

void buffer_rl::dext(Event x, double t) {
    // Primero se descuenta el tiempo transcurrido; despues, si corresponde,
    // se programa una salida inmediata (sigma = 0).
    sigma = sigma - e;

    if (x.port == 0){
        // Observacion que llega desde el entorno
        Observacion *obs = (Observacion *) x.value;

        if(tiene_accion){
            cant_guardados ++; 
            transicion_en_espera.next_state = obs -> state;
            transicion_en_espera.reward = obs -> reward;
            transicion_en_espera.terminated = obs -> terminated;
            transicion_en_espera.truncated = obs -> truncated;
            agregar(transicion_en_espera);
            pasos ++;
            tiene_accion = false;
            if((tamanio >= batch_size) && (cant_guardados % M_optimizar == 0)){
                sigma = 0.0;
            }
        }

        if(obs -> terminated || obs -> truncated){
            // Fin del episodio: el estado terminal NO es el inicio de una
            // nueva transicion. El entorno envia a continuacion el estado
            // reiniciado, que es el que se guarda como "state".
            episodios ++;
            pasos = 0;
            transicion_en_espera = Transition{};
        } else {
            transicion_en_espera = Transition{};
            transicion_en_espera.state = obs -> state;
        }

    }else if(x.port == 1){
        // Puerto 1: accion elegida por el agente
        transicion_en_espera.action = *(int *) x.value;
        tiene_accion = true;
    }
}

void buffer_rl::exit() {
	// TODO: es para liberar memoria
}

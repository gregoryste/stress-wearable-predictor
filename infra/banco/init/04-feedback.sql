CREATE TABLE IF NOT EXISTS demo.feedback_intervencoes (
    usuario TEXT NOT NULL,
    ultimo_id BIGINT NOT NULL,
    ajudou BOOLEAN NOT NULL,
    respondido_em TIMESTAMPTZ NOT NULL DEFAULT now(),

    PRIMARY KEY (usuario, ultimo_id),
    FOREIGN KEY (usuario, ultimo_id)
        REFERENCES demo.predicoes (usuario, ultimo_id)
);
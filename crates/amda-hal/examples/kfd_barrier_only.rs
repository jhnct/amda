//! Submits one `BarrierAnd` packet with no dependency and a completion signal, without a shader.
//! A completed signal shows that the AQL queue and the command processor work; a timeout shows
//! that the queue setup is wrong, independently of shader execution.

use amda_hal::{
    encode_aql_header, try_open_kfd_backend, AqlPacketType, BarrierAndPacket, FenceScope,
};

fn main() {
    let backend = try_open_kfd_backend().expect("open /dev/kfd backend");
    let queue = backend.create_queue(0, 64).expect("create AQL queue");
    let signal = backend.create_signal(1).expect("create completion signal");

    let packet = BarrierAndPacket {
        header: encode_aql_header(
            AqlPacketType::BarrierAnd,
            true,
            FenceScope::System,
            FenceScope::System,
        ),
        reserved0: 0,
        reserved1: 0,
        dep_signal: [0; 5],
        reserved2: 0,
        completion_signal: signal.0,
    };
    backend
        .submit_aql_packet(queue, &packet.to_bytes())
        .expect("submit barrier packet");

    match backend.signal_wait(signal, 0) {
        Ok(()) => println!("PASS: barrier-only packet completed (queue and CP work)"),
        Err(e) => {
            let value = backend.signal_load(signal);
            println!("FAIL: barrier-only packet did not complete: {e} (signal value {value:?})");
            std::process::exit(1);
        }
    }
}

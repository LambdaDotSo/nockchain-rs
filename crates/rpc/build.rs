fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto_root = "../../proto";
    println!("cargo:rerun-if-changed={proto_root}");
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(
            &[
                format!("{proto_root}/nockchain/public/v2/nockchain.proto"),
                format!("{proto_root}/nockchain/private/v1/nockapp.proto"),
                format!("{proto_root}/nockr/v3/nockr.proto"),
            ],
            &[proto_root],
        )?;
    Ok(())
}

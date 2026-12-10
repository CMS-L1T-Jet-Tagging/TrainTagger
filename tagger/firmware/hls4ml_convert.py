from argparse import ArgumentParser

from tagger.model.common import fromFolder

from tagger.firmware.jettagger_adapter import write_jettagger_adapter

if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument('-m', '--model_path', default='output/baseline', help='Input model path for conversion')
    parser.add_argument(
        '-o', '--outpath', default='firmware/L1TSC4NGJetModel', help='Jet tagger synthesized output directory'
    )

    args = parser.parse_args()

    # Load the model
    model = fromFolder(args.model_path)
    model.firmware_convert(args.outpath, build=False)

    print('Wrote', write_jettagger_adapter(model), args.outpath)
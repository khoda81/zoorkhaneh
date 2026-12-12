declare module "plotly.js-basic-dist-min" {
  const Plotly: {
    react(id: string, traces: unknown[], layout: object, config: object): Promise<unknown>;
  };
  export default Plotly;
}

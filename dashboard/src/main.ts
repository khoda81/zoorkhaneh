import { mount } from "svelte";
import { defineQDial, defineQSlider } from "@qbar/qbar/element";
import "./app.css";
import "./player.css";
import App from "./App.svelte";

defineQDial();
defineQSlider();
mount(App, { target: document.body });
